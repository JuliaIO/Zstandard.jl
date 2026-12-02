# Zstandard compressor (RFC 8878), structured after the reference implementation.
#
#   * A level table selects a match-finding strategy and its parameters:
#     fast (single hash), dfast (long + short hash), greedy / lazy / lazy2
#     (hash chain with lazy evaluation). All parsers try repeat offsets first.
#   * The input is compressed in blocks of up to 128 KiB; hash tables persist
#     across blocks so matches can reach back a full window.
#   * Sequences are entropy coded with FSE using cost-based selection between
#     predefined, RLE, freshly-built and repeated tables. Literals are Huffman
#     coded (direct or FSE-compressed weights, 1 or 4 streams), or reuse the
#     previous block's table (treeless) when cheaper.

module Encoder

using ..XXHash: xxh64, content_checksum, ChecksumState, checksum_update!, checksum_digest
import ..Decoder: LL_BASE, LL_BITS, ML_BASE, ML_BITS, LL_DEFAULT_NORM, ML_DEFAULT_NORM,
                  OF_DEFAULT_NORM, MAGIC_NUMBER, BLOCK_SIZE_MAX, ZstandardDictionary, has_entropy,
                  prefetch


const MIN_LEVEL = -7
const MAX_LEVEL = 22
const HUF_MAX_BITS = 11
const LL_MAX_AL = 9
const ML_MAX_AL = 9
const OF_MAX_AL = 8
const MIN_MATCH = 3

# ---------------------------------------------------------------------------
# Compression parameters (after ZSTD_defaultCParameters for large inputs)
# ---------------------------------------------------------------------------

@enum Strategy S_FAST S_DFAST S_GREEDY S_LAZY S_LAZY2 S_BTLAZY2 S_BTOPT S_BTULTRA S_BTULTRA2

"""
    Tuning

The encoder's choices that depart from libzstd's: each was measured to give
smaller output (or faster compression) on common inputs, with libzstd's choice
kept as the alternative. Two presets: `TUNING_DEFAULT` (these departures) and
`TUNING_LIBZSTD` (libzstd's choices). Even with `TUNING_LIBZSTD` the output is
not byte-identical to libzstd's: the match finders differ in places (rows for
libzstd's small-window hash chains, the optimal parser's details).

The setting in use is `tuning()`, read when a frame starts (and when a
dictionary is prepared or trained); set it with `set_tuning!`. It is internal
for now (a user-facing switch, e.g. with Preferences.jl, can build on it).

Fields (default; libzstd):
- `dms_far_min4` (4096; no limit): with an attached dictionary at fast and
  dfast with a minimum match of 4, a 4-byte match further back than this is
  skipped, as its offset costs about as much as the literals it replaces (up
  to 3% smaller output on small text records with 16-64 KB dictionaries, never
  larger in `test/benchmark/dict_sweep.jl`).
- `attach_own_log_extra` (1; 0): an attached dictionary's input gets its own
  hash tables this many sizes above the input's parameter row (fewer
  collisions, slightly smaller output at fast and dfast, no measurable cost).
- `prepared_fast_hash_log_max` (16; 0, off): a prepared dictionary's fast and
  dfast hash table is sized for the dictionary, up to 2^this entries, rather
  than libzstd's CDict row (1.5% smaller output on small JSON records at level
  1; searched in place, so its size costs nothing per call).
- `prepared_rows_within_window` (true; false): a prepared dictionary's row
  tables (greedy to lazy2) are capped at 2^window_log entries, which already
  cover every dictionary and input position (smaller tables to copy).
- `window_per_position` (true; false): fast and dfast reach a full window back
  from each position; libzstd's bound is per block (window - block size at a
  block's start). Matters only for inputs larger than the window (2.5-3.6%
  smaller output at levels 1 and 3 with window_log=17).
- `train_steps` (8; 4) and `train_d` (0, both 6 and 8; 8): `train_dictionary`'s
  default search (`ZDICT_trainFromBuffer`'s is d=8, steps=4): 0.5% better
  dictionaries for three times the training time.
- `small_window_hash_chains` (true; true): greedy to lazy2 search hash chains
  rather than rows when the window is at most 16 KiB (small inputs, and
  prepared dictionaries under ~16 KB), as libzstd. With false, rows always.
- `dms_fast_two_candidates` (true; false): a prepared dictionary at the fast
  strategy keeps two hash tables, one with each hash's newest position and
  one filled as libzstd's CDict (every third position, the others only into
  empty slots), and an attached input takes the longer of their two matches.
  Which single candidate does better depends on the dictionary (up to 8%
  either way at levels 1 and 2); both together give 0.8% smaller output at
  the fast levels in `test/benchmark/dict_sweep.jl`'s sets (never larger),
  for 0-15% more time per input. With false, the one table libzstd keeps.
"""
Base.@kwdef struct Tuning
    dms_far_min4::Int = 4096
    attach_own_log_extra::Int = 1
    prepared_fast_hash_log_max::Int = 16
    prepared_rows_within_window::Bool = true
    window_per_position::Bool = true
    train_steps::Int = 8
    train_d::Int = 0
    small_window_hash_chains::Bool = true
    dms_fast_two_candidates::Bool = true
end

const TUNING_DEFAULT = Tuning()
const TUNING_LIBZSTD = Tuning(dms_far_min4=typemax(Int), attach_own_log_extra=0,
                              prepared_fast_hash_log_max=0, prepared_rows_within_window=false,
                              window_per_position=false, train_steps=4, train_d=8,
                              dms_fast_two_candidates=false)
const CURRENT_TUNING = Ref(TUNING_DEFAULT)

"""
    tuning() -> Tuning

The encoder tuning in use (see `Tuning`).
"""
tuning() = CURRENT_TUNING[]

"""
    set_tuning!(t::Tuning) -> Tuning

Use `t` for frames started (and dictionaries prepared or trained) from now on,
in every task: a process-wide setting, not for switching per call. Returns the
previous setting.
"""
function set_tuning!(t::Tuning)
    t.dms_far_min4 >= 4 || throw(ArgumentError("dms_far_min4 must be at least 4"))
    0 <= t.attach_own_log_extra <= 4 || throw(ArgumentError("attach_own_log_extra must be in 0:4"))
    0 <= t.prepared_fast_hash_log_max <= 30 || throw(ArgumentError("prepared_fast_hash_log_max must be in 0:30"))
    t.train_steps >= 1 || throw(ArgumentError("train_steps must be at least 1"))
    t.train_d in (0, 6, 8) || throw(ArgumentError("train_d must be 0 (6 and 8), 6 or 8"))
    old = CURRENT_TUNING[]
    CURRENT_TUNING[] = t
    return old
end

struct CParams
    window_log::Int
    chain_log::Int
    hash_log::Int
    search_log::Int
    min_match::Int
    target_length::Int
    strategy::Strategy
end

# window, chain, hash, search, minMatch, targetLength, strategy: libzstd's
# tables, one per input size class (ZSTD_defaultCParameters).
# Greedy/lazy levels find matches with libzstd's row-based match finder (rows
# of 2^clamp(searchLog, 4, 6) entries; chainLog is unused), or with hash chains
# of 2^chainLog entries for windows of at most 16 KiB; btlazy2 and the
# optimal parser use a binary tree of 2^(chainLog-1) positions. For the optimal
# parser, targetLength is the "sufficient" match length.
# libzstd 1.5.7 parameters for inputs over 256 KiB (or of unknown size)
const LEVEL_TABLE = CParams[
    CParams(19, 12, 13, 1, 6, 1, S_FAST),       # base for negative levels
    CParams(19, 13, 14, 1, 7, 0, S_FAST),       # level  1
    CParams(20, 15, 16, 1, 6, 0, S_FAST),       # level  2
    CParams(21, 16, 17, 1, 5, 0, S_DFAST),      # level  3
    CParams(21, 18, 18, 1, 5, 0, S_DFAST),      # level  4
    CParams(21, 18, 19, 3, 5, 2, S_GREEDY),     # level  5
    CParams(21, 18, 19, 3, 5, 4, S_LAZY),       # level  6
    CParams(21, 19, 20, 4, 5, 8, S_LAZY),       # level  7
    CParams(21, 19, 20, 4, 5, 16, S_LAZY2),     # level  8
    CParams(22, 20, 21, 4, 5, 16, S_LAZY2),     # level  9
    CParams(22, 21, 22, 5, 5, 16, S_LAZY2),     # level 10
    CParams(22, 21, 22, 6, 5, 16, S_LAZY2),     # level 11
    CParams(22, 22, 23, 6, 5, 32, S_LAZY2),     # level 12
    CParams(22, 22, 22, 4, 5, 32, S_BTLAZY2),   # level 13
    CParams(22, 22, 23, 5, 5, 32, S_BTLAZY2),   # level 14
    CParams(22, 23, 23, 6, 5, 32, S_BTLAZY2),   # level 15
    CParams(22, 22, 22, 5, 5, 48, S_BTOPT),     # level 16
    CParams(23, 23, 22, 5, 4, 64, S_BTOPT),     # level 17
    CParams(23, 23, 22, 6, 3, 64, S_BTULTRA),   # level 18
    CParams(23, 24, 22, 7, 3, 256, S_BTULTRA2), # level 19
    CParams(25, 25, 23, 7, 3, 256, S_BTULTRA2), # level 20
    CParams(26, 26, 24, 7, 3, 512, S_BTULTRA2), # level 21
    CParams(27, 27, 25, 9, 3, 999, S_BTULTRA2), # level 22
]

# libzstd 1.5.7 parameters for inputs up to 256 KiB
const LEVEL_TABLE_256K = CParams[
    CParams(18, 12, 13, 1, 5, 1, S_FAST),       # base for negative levels
    CParams(18, 13, 14, 1, 6, 0, S_FAST),       # level  1
    CParams(18, 14, 14, 1, 5, 0, S_DFAST),      # level  2
    CParams(18, 16, 16, 1, 4, 0, S_DFAST),      # level  3
    CParams(18, 16, 17, 3, 5, 2, S_GREEDY),     # level  4
    CParams(18, 17, 18, 5, 5, 2, S_GREEDY),     # level  5
    CParams(18, 18, 19, 3, 5, 4, S_LAZY),       # level  6
    CParams(18, 18, 19, 4, 4, 4, S_LAZY),       # level  7
    CParams(18, 18, 19, 4, 4, 8, S_LAZY2),      # level  8
    CParams(18, 18, 19, 5, 4, 8, S_LAZY2),      # level  9
    CParams(18, 18, 19, 6, 4, 8, S_LAZY2),      # level 10
    CParams(18, 18, 19, 5, 4, 12, S_BTLAZY2),   # level 11
    CParams(18, 19, 19, 7, 4, 12, S_BTLAZY2),   # level 12
    CParams(18, 18, 19, 4, 4, 16, S_BTOPT),     # level 13
    CParams(18, 18, 19, 4, 3, 32, S_BTOPT),     # level 14
    CParams(18, 18, 19, 6, 3, 128, S_BTOPT),    # level 15
    CParams(18, 19, 19, 6, 3, 128, S_BTULTRA),  # level 16
    CParams(18, 19, 19, 8, 3, 256, S_BTULTRA),  # level 17
    CParams(18, 19, 19, 6, 3, 128, S_BTULTRA2), # level 18
    CParams(18, 19, 19, 8, 3, 256, S_BTULTRA2), # level 19
    CParams(18, 19, 19, 10, 3, 512, S_BTULTRA2),# level 20
    CParams(18, 19, 19, 12, 3, 512, S_BTULTRA2),# level 21
    CParams(18, 19, 19, 13, 3, 999, S_BTULTRA2),# level 22
]

# libzstd 1.5.7 parameters for inputs up to 128 KiB
const LEVEL_TABLE_128K = CParams[
    CParams(17, 12, 12, 1, 5, 1, S_FAST),       # base for negative levels
    CParams(17, 12, 13, 1, 6, 0, S_FAST),       # level  1
    CParams(17, 13, 15, 1, 5, 0, S_FAST),       # level  2
    CParams(17, 15, 16, 2, 5, 0, S_DFAST),      # level  3
    CParams(17, 17, 17, 2, 4, 0, S_DFAST),      # level  4
    CParams(17, 16, 17, 3, 4, 2, S_GREEDY),     # level  5
    CParams(17, 16, 17, 3, 4, 4, S_LAZY),       # level  6
    CParams(17, 16, 17, 3, 4, 8, S_LAZY2),      # level  7
    CParams(17, 16, 17, 4, 4, 8, S_LAZY2),      # level  8
    CParams(17, 16, 17, 5, 4, 8, S_LAZY2),      # level  9
    CParams(17, 16, 17, 6, 4, 8, S_LAZY2),      # level 10
    CParams(17, 17, 17, 5, 4, 8, S_BTLAZY2),    # level 11
    CParams(17, 18, 17, 7, 4, 12, S_BTLAZY2),   # level 12
    CParams(17, 18, 17, 3, 4, 12, S_BTOPT),     # level 13
    CParams(17, 18, 17, 4, 3, 32, S_BTOPT),     # level 14
    CParams(17, 18, 17, 6, 3, 256, S_BTOPT),    # level 15
    CParams(17, 18, 17, 6, 3, 128, S_BTULTRA),  # level 16
    CParams(17, 18, 17, 8, 3, 256, S_BTULTRA),  # level 17
    CParams(17, 18, 17, 10, 3, 512, S_BTULTRA), # level 18
    CParams(17, 18, 17, 5, 3, 256, S_BTULTRA2), # level 19
    CParams(17, 18, 17, 7, 3, 512, S_BTULTRA2), # level 20
    CParams(17, 18, 17, 9, 3, 512, S_BTULTRA2), # level 21
    CParams(17, 18, 17, 11, 3, 999, S_BTULTRA2),# level 22
]

# libzstd 1.5.7 parameters for inputs up to 16 KiB
const LEVEL_TABLE_16K = CParams[
    CParams(14, 12, 13, 1, 5, 1, S_FAST),       # base for negative levels
    CParams(14, 14, 15, 1, 5, 0, S_FAST),       # level  1
    CParams(14, 14, 15, 1, 4, 0, S_FAST),       # level  2
    CParams(14, 14, 15, 2, 4, 0, S_DFAST),      # level  3
    CParams(14, 14, 14, 4, 4, 2, S_GREEDY),     # level  4
    CParams(14, 14, 14, 3, 4, 4, S_LAZY),       # level  5
    CParams(14, 14, 14, 4, 4, 8, S_LAZY2),      # level  6
    CParams(14, 14, 14, 6, 4, 8, S_LAZY2),      # level  7
    CParams(14, 14, 14, 8, 4, 8, S_LAZY2),      # level  8
    CParams(14, 15, 14, 5, 4, 8, S_BTLAZY2),    # level  9
    CParams(14, 15, 14, 9, 4, 8, S_BTLAZY2),    # level 10
    CParams(14, 15, 14, 3, 4, 12, S_BTOPT),     # level 11
    CParams(14, 15, 14, 4, 3, 24, S_BTOPT),     # level 12
    CParams(14, 15, 14, 5, 3, 32, S_BTULTRA),   # level 13
    CParams(14, 15, 15, 6, 3, 64, S_BTULTRA),   # level 14
    CParams(14, 15, 15, 7, 3, 256, S_BTULTRA),  # level 15
    CParams(14, 15, 15, 5, 3, 48, S_BTULTRA2),  # level 16
    CParams(14, 15, 15, 6, 3, 128, S_BTULTRA2), # level 17
    CParams(14, 15, 15, 7, 3, 256, S_BTULTRA2), # level 18
    CParams(14, 15, 15, 8, 3, 256, S_BTULTRA2), # level 19
    CParams(14, 15, 15, 8, 3, 512, S_BTULTRA2), # level 20
    CParams(14, 15, 15, 9, 3, 512, S_BTULTRA2), # level 21
    CParams(14, 15, 15, 10, 3, 999, S_BTULTRA2),# level 22
]

const LEVEL_TABLES = (LEVEL_TABLE, LEVEL_TABLE_256K, LEVEL_TABLE_128K, LEVEL_TABLE_16K)

"""
    ParameterOverrides

Explicit compression parameters replacing a level's defaults (`-1` = unset).
Build with [`parameter_overrides`](@ref).
"""
struct ParameterOverrides
    window_log::Int
    chain_log::Int
    hash_log::Int
    search_log::Int
    min_match::Int
    target_length::Int
    strategy::Int        # Int(Strategy) or -1
end

const NO_OVERRIDES = ParameterOverrides(-1, -1, -1, -1, -1, -1, -1)

# Reference prefix (libzstd's ZSTD_CCtx_refPrefix): raw content serving as
# history, recorded in the frame by nothing (no dictionary ID). As
# `zstd --patch-from`, the window is widened (up to 128 MiB) to reach back into
# the whole prefix, unless `window_log` is given.
function prefix_dict(prefix, dict)
    prefix === nothing && return dict
    dict === nothing || throw(ArgumentError("prefix and dict cannot be combined"))
    return ZstandardDictionary(prefix)
end

function prefix_params(params::ParameterOverrides, prefix, level, n::Integer)
    (prefix === nothing || params.window_log >= 0) && return params
    need = 64 - leading_zeros(UInt64(max(length(prefix) + n - 1, 1)))
    lvl = level === nothing ? 3 : Int(level)
    have = compression_parameters(lvl, length(prefix) + n, params).window_log
    need <= have && return params
    o = params
    return ParameterOverrides(min(need, 27), o.chain_log, o.hash_log, o.search_log, o.min_match,
                                      o.target_length, o.strategy)
end

"""
    FrameOptions(; content_size=true, dict_id=true, magicless=false)

Frame header options (libzstd's `ZSTD_c_contentSizeFlag`, `ZSTD_c_dictIDFlag`
and the `ZSTD_f_zstd1_magicless` format): whether the header records the
content size and the dictionary ID, and whether the frame starts with the
magic number. A magicless frame can only be read by a decoder told to
expect it.
"""
struct FrameOptions
    content_size::Bool
    dict_id::Bool
    magicless::Bool
    target_block_size::Int      # aim for compressed blocks of about this size (0: off)
end
function FrameOptions(; content_size::Bool=true, dict_id::Bool=true, magicless::Bool=false,
                      target_block_size::Union{Nothing,Integer}=nothing)
    t = target_block_size === nothing ? 0 : Int(target_block_size)
    (t == 0 || 1340 <= t <= BLOCK_SIZE_MAX) ||
        throw(ArgumentError("target_block_size must be in 1340:$(BLOCK_SIZE_MAX) (as libzstd)"))
    return FrameOptions(content_size, dict_id, magicless, t)
end
const DEFAULT_FRAME = FrameOptions()

# libzstd strategy names
const STRATEGY_NAMES = Dict(:fast => S_FAST, :dfast => S_DFAST, :greedy => S_GREEDY,
                            :lazy => S_LAZY, :lazy2 => S_LAZY2, :btlazy2 => S_BTLAZY2,
                            :btopt => S_BTOPT, :btultra => S_BTULTRA, :btultra2 => S_BTULTRA2)

function checked_param(name::Symbol, v, lo::Int, hi::Int)
    v === nothing && return -1
    v isa Integer || throw(ArgumentError("$name must be an integer"))
    lo <= v <= hi || throw(ArgumentError("$name = $v is outside $lo:$hi"))
    return Int(v)
end

"""
    parameter_overrides(; window_log, hash_log, chain_log, search_log, min_match,
                          target_length, strategy) -> ParameterOverrides

Validate explicit compression parameters (each `nothing` = the level's value),
with the meaning of libzstd's `ZSTD_c_*` parameters:

- `window_log` (10-30): log2 of the maximum match distance (window size)
- `hash_log` (6-27): log2 of the main hash table size
- `chain_log` (6-28): log2 of the chain / secondary table size (for the
  greedy and lazy strategies, used only by the hash chains of windows of at
  most 16 KiB; their row-based match finder sizes rows from `search_log`, as
  in libzstd)
- `search_log` (1-26): log2 of the number of match candidates searched
- `min_match` (3-7): minimum match length searched for (the match finders
  use 4-7 for fast/dfast, 4-6 for greedy/lazy, 3-4 for btopt/btultra)
- `target_length` (0-131072): for fast, a step size (acceleration); for
  btopt/btultra, a length taken without optimizing (unused by greedy/lazy,
  as in libzstd)
- `strategy`: `:fast`, `:dfast`, `:greedy`, `:lazy`, `:lazy2`, `:btlazy2`,
  `:btopt`, `:btultra` or `:btultra2` (libzstd's strategies)

Parameters are adapted to the input size afterwards, as in libzstd (e.g.
the window shrinks for small inputs).
"""
function parameter_overrides(; window_log=nothing, hash_log=nothing, chain_log=nothing,
                             search_log=nothing, min_match=nothing, target_length=nothing,
                             strategy=nothing)
    st = -1
    if strategy !== nothing
        haskey(STRATEGY_NAMES, strategy) ||
            throw(ArgumentError("unknown strategy $(repr(strategy)); use one of " *
                                join(repr.(sort(collect(keys(STRATEGY_NAMES)))), ", ")))
        st = Int(STRATEGY_NAMES[strategy])
    end
    ParameterOverrides(checked_param(:window_log, window_log, 10, 30),
                       checked_param(:chain_log, chain_log, 6, 28),
                       checked_param(:hash_log, hash_log, 6, 27),
                       checked_param(:search_log, search_log, 1, 26),
                       checked_param(:min_match, min_match, 3, 7),
                       checked_param(:target_length, target_length, 0, 1 << 17), st)
end

pick(v::Int, default) = v >= 0 ? v : default

apply_overrides(p::CParams, ov::ParameterOverrides) =
    ov === NO_OVERRIDES ? p :
    CParams(pick(ov.window_log, p.window_log), pick(ov.chain_log, p.chain_log),
            pick(ov.hash_log, p.hash_log), pick(ov.search_log, p.search_log),
            pick(ov.min_match, p.min_match), pick(ov.target_length, p.target_length),
            ov.strategy >= 0 ? Strategy(ov.strategy) : p.strategy)

"""Block size for parameters `p`: RFC 8878 limits blocks to
`Block_Maximum_Size = min(Window_Size, 128 KiB)`."""
block_size(p::CParams) = min(BLOCK_SIZE_MAX, 1 << p.window_log)

"""The level as compression uses it: clamped to MIN_LEVEL:MAX_LEVEL, with 0 meaning 3."""
normalize_level(level::Integer) = (l = clamp(Int(level), MIN_LEVEL, MAX_LEVEL); l == 0 ? 3 : l)

"""
    compression_parameters(level, src_size[, overrides]) -> CParams

Parameters for `level`, shrunk for small inputs as the reference
implementation does (smaller tables for small data are faster and lose
nothing).
"""
function compression_parameters(level::Integer, src_size::Integer,
                                ov::ParameterOverrides=NO_OVERRIDES)
    level = normalize_level(level)
    # table by size class (ZSTD_getCParams_internal)
    tid = src_size < 0 ? 0 : (src_size <= 256 << 10) + (src_size <= 128 << 10) + (src_size <= 16 << 10)
    tab = LEVEL_TABLES[tid + 1]
    p = level < 0 ? tab[1] : tab[level + 1]
    target = level < 0 ? -level : p.target_length
    # explicit parameters replace the level's, then everything is adapted to
    # the input size (as ZSTD_getCParamsFromCCtxParams + ZSTD_adjustCParams_internal)
    p = apply_overrides(p, ov)
    ov.target_length >= 0 && (target = ov.target_length)
    wlog = p.window_log; clog = p.chain_log; hlog = p.hash_log
    if src_size >= 0
        src_log = src_size < 64 ? 6 : 64 - leading_zeros(UInt64(src_size - 1))
        wlog = min(wlog, src_log)
        hlog = min(hlog, wlog + 1)
        btscale = p.strategy >= S_BTLAZY2 ? 1 : 0          # ZSTD_cycleLog
        clog - btscale > wlog && (clog = wlog + btscale)
    end
    wlog = max(wlog, 10)                                  # ZSTD_WINDOWLOG_ABSOLUTEMIN
    hlog = max(hlog, 6); clog = max(clog, 6)
    return CParams(wlog, clog, hlog, p.search_log, p.min_match, target, p.strategy)
end

# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

@inline load64(p::Ptr{UInt8}) = ltoh(unsafe_load(Ptr{UInt64}(p)))
@inline load32(p::Ptr{UInt8}) = ltoh(unsafe_load(Ptr{UInt32}(p)))
@inline store64(p::Ptr{UInt8}, v::UInt64) = unsafe_store!(Ptr{UInt64}(p), htol(v))
@inline highbit(x::Integer) = 63 - leading_zeros(UInt64(x))

"""Number of equal bytes at `a` and `b`, not reading at or beyond `alimit`."""
@inline function zcount(a::Ptr{UInt8}, b::Ptr{UInt8}, alimit::Ptr{UInt8})
    start = a
    while a + 8 <= alimit
        d = load64(a) ⊻ load64(b)
        if d != 0
            return Int(a - start) + (trailing_zeros(d) >> 3)
        end
        a += 8; b += 8
    end
    while a < alimit && unsafe_load(a) == unsafe_load(b)
        a += 1; b += 1
    end
    return Int(a - start)
end

# Hashes of the first `mls` bytes at p (reads 8 bytes).
const PRIME3 = 0x9E3779B1
const PRIME4 = 0x9E3779B1
const PRIME5 = 0x000000CF1BBCDCBB
const PRIME6 = 0x0000CF1BBCDCBF9B
const PRIME7 = 0x00CF1BBCDCBFA563
const PRIME8 = 0xCF1BBCDCB7A56463
@inline function zhash(p::Ptr{UInt8}, hlog::Int, mls::Int)
    if mls == 3
        return Int(((load32(p) << 8) * PRIME3) >> ((32 - hlog) & 31))
    elseif mls == 4
        return Int((load32(p) * PRIME4) >> ((32 - hlog) & 31))
    elseif mls == 5
        return Int(((load64(p) << 24) * PRIME5) >> ((64 - hlog) & 63))
    elseif mls == 6
        return Int(((load64(p) << 16) * PRIME6) >> ((64 - hlog) & 63))
    elseif mls == 7
        return Int(((load64(p) << 8) * PRIME7) >> ((64 - hlog) & 63))
    else
        return Int((load64(p) * PRIME8) >> ((64 - hlog) & 63))
    end
end

# ---------------------------------------------------------------------------
# Sequence store
# ---------------------------------------------------------------------------

mutable struct SeqStore
    lit::Vector{UInt8}
    nlit::Int
    ll::Vector{UInt32}
    ml::Vector{UInt32}
    off::Vector{UInt32}     # raw match distance
    nseq::Int
    wlimit::Ptr{UInt8}      # literals ending at or before this may be copied in 16-byte chunks
end
SeqStore() = SeqStore(Vector{UInt8}(undef, BLOCK_SIZE_MAX + 32), 0,
                      Vector{UInt32}(undef, BLOCK_SIZE_MAX ÷ 3 + 2),
                      Vector{UInt32}(undef, BLOCK_SIZE_MAX ÷ 3 + 2),
                      Vector{UInt32}(undef, BLOCK_SIZE_MAX ÷ 3 + 2), 0, C_NULL)

@inline function store_seq!(ss::SeqStore, anchor::Ptr{UInt8}, ll::Int, offset::Int, ml::Int)
    if ll > 0
        GC.@preserve ss begin
            dst = pointer(ss.lit) + ss.nlit
            if anchor + ll <= ss.wlimit && ll <= 32
                # wildcopy: may write up to 15 bytes past (the literal buffer has slack)
                unsafe_store!(Ptr{UInt128}(dst), unsafe_load(Ptr{UInt128}(anchor)))
                ll > 16 && unsafe_store!(Ptr{UInt128}(dst + 16), unsafe_load(Ptr{UInt128}(anchor + 16)))
            else
                unsafe_copyto!(dst, anchor, ll)
            end
        end
        ss.nlit += ll
    end
    n = ss.nseq + 1
    @inbounds ss.ll[n] = ll % UInt32
    @inbounds ss.ml[n] = ml % UInt32
    @inbounds ss.off[n] = offset % UInt32
    ss.nseq = n
    return nothing
end

@inline function store_last_literals!(ss::SeqStore, anchor::Ptr{UInt8}, n::Int)
    if n > 0
        GC.@preserve ss unsafe_copyto!(pointer(ss.lit) + ss.nlit, anchor, n)
        ss.nlit += n
    end
end

# ---------------------------------------------------------------------------
# Match finders. Each parses [istart, iend) of the input whose first byte is
# `base` (positions are 1-based offsets from base, 0 = empty slot) and fills
# the SeqStore. `lowlimit` is the lowest valid match position (window).
# Return the updated parser repeat offsets.
# ---------------------------------------------------------------------------

const K_SEARCH_STRENGTH = 8
const HASH_READ_SIZE = 8

@inline pos_of(p::Ptr{UInt8}, base::Ptr{UInt8}) = Int(p - base) + 1
@inline ptr_of(i::Integer, base::Ptr{UInt8}) = base + (i - 1)

const K_STEP_INCR = 1 << (K_SEARCH_STRENGTH - 1)

# libzstd 1.5's ZSTD_compressBlock_fast_noDict_generic: two adjacent positions
# per step (ip0, ip1) with the repcode checked ahead at ip2; the step starts at
# targetLength + 1 (at least 2) and grows by one every K_STEP_INCR bytes
# without a match.
function parse_fast!(ss::SeqStore, htab::Vector{Int32}, hlog::Int, mls::Int, step0::Int,
                     base::Ptr{UInt8}, istart::Ptr{UInt8}, iend::Ptr{UInt8}, lowlimit::Int,
                     rep1::Int, rep2::Int, window::Int=typemax(Int) >> 2)
    ilimit = iend - HASH_READ_SIZE
    anchor = istart
    ip0 = istart
    lowp = ptr_of(lowlimit, base)
    ip0 == lowp && (ip0 += 1)
    stepsize = max(step0, 2)
    # repeat offsets reaching before the window are invalid in this block
    maxrep = pos_of(ip0, base) - lowlimit
    saved1 = 0; saved2 = 0
    rep2 > maxrep && (saved2 = rep2; rep2 = 0)
    rep1 > maxrep && (saved1 = rep1; rep1 = 0)
    GC.@preserve htab begin
        ht = pointer(htab)
        @inbounds while true
            # _start
            step = stepsize
            nextstep = ip0 + K_STEP_INCR
            ip1 = ip0 + 1
            ip2 = ip0 + step
            ip3 = ip2 + 1
            ip3 >= ilimit && break
            hash0 = zhash(ip0, hlog, mls)
            hash1 = zhash(ip1, hlog, mls)
            midx = Int(unsafe_load(ht, hash0 + 1))
            found = 0          # 1: repcode at ip0 (match0 set), 2: new offset at ip0 (midx)
            cur0 = 0
            match0 = ip0
            while true
                cur0 = pos_of(ip0, base)
                unsafe_store!(ht, cur0 % Int32, hash0 + 1)
                if rep1 > 0 && load32(ip2) == load32(ip2 - rep1)
                    ip0 = ip2
                    match0 = ip0 - rep1
                    if match0 > lowp && unsafe_load(ip0 - 1) == unsafe_load(match0 - 1)
                        ip0 -= 1; match0 -= 1
                    end
                    unsafe_store!(ht, pos_of(ip1, base) % Int32, hash1 + 1)
                    found = 1
                    break
                end
                if midx >= lowlimit && midx > 0 && cur0 - midx <= window && load32(ptr_of(midx, base)) == load32(ip0)
                    unsafe_store!(ht, pos_of(ip1, base) % Int32, hash1 + 1)
                    found = 2
                    break
                end
                midx = Int(unsafe_load(ht, hash1 + 1))
                hash0 = hash1
                hash1 = zhash(ip2, hlog, mls)
                ip0 = ip1; ip1 = ip2; ip2 = ip3
                cur0 = pos_of(ip0, base)
                unsafe_store!(ht, cur0 % Int32, hash0 + 1)
                if midx >= lowlimit && midx > 0 && cur0 - midx <= window && load32(ptr_of(midx, base)) == load32(ip0)
                    step <= 4 && unsafe_store!(ht, pos_of(ip1, base) % Int32, hash1 + 1)
                    found = 2
                    break
                end
                midx = Int(unsafe_load(ht, hash1 + 1))
                hash0 = hash1
                hash1 = zhash(ip2, hlog, mls)
                ip0 = ip1; ip1 = ip2
                ip2 = ip0 + step
                ip3 = ip1 + step
                if ip2 >= nextstep
                    step += 1
                    nextstep += K_STEP_INCR
                end
                ip3 < ilimit || break
            end
            found == 0 && break
            if found == 2
                match0 = ptr_of(midx, base)
                rep2 = rep1
                rep1 = Int(ip0 - match0)
                while ip0 > anchor && match0 > lowp && unsafe_load(ip0 - 1) == unsafe_load(match0 - 1)
                    ip0 -= 1; match0 -= 1
                end
            end
            # _match
            ml = zcount(ip0, match0, iend)
            store_seq!(ss, anchor, Int(ip0 - anchor), Int(ip0 - match0), ml)
            ip0 += ml
            anchor = ip0
            if ip0 <= ilimit
                p2 = ptr_of(cur0 + 2, base)
                unsafe_store!(ht, (cur0 + 2) % Int32, zhash(p2, hlog, mls) + 1)
                unsafe_store!(ht, pos_of(ip0 - 2, base) % Int32, zhash(ip0 - 2, hlog, mls) + 1)
                while rep2 > 0 && ip0 <= ilimit && load32(ip0) == load32(ip0 - rep2)
                    rl = zcount(ip0 + 4, ip0 + 4 - rep2, iend) + 4
                    rep1, rep2 = rep2, rep1
                    unsafe_store!(ht, pos_of(ip0, base) % Int32, zhash(ip0, hlog, mls) + 1)
                    store_seq!(ss, anchor, 0, rep1, rl)
                    ip0 += rl
                    anchor = ip0
                end
            end
        end
    end
    store_last_literals!(ss, anchor, Int(iend - anchor))
    saved2 = (saved1 != 0 && rep1 != 0) ? saved1 : saved2
    return (rep1 != 0 ? rep1 : saved1), (rep2 != 0 ? rep2 : saved2)
end

# libzstd 1.5's ZSTD_compressBlock_doubleFast_noDict_generic: a long (8-byte)
# and a short (mls-byte) hash table; the long hash of the next position is
# computed ahead, and the step grows by one every 256 bytes without a match.
function parse_dfast!(ss::SeqStore, hlong::Vector{Int32}, hllog::Int, hsmall::Vector{Int32},
                      hslog::Int, mls::Int, base::Ptr{UInt8}, istart::Ptr{UInt8}, iend::Ptr{UInt8},
                      lowlimit::Int, rep1::Int, rep2::Int, window::Int=typemax(Int) >> 2)
    ilimit = iend - HASH_READ_SIZE
    anchor = istart
    ip = istart
    lowp = ptr_of(lowlimit, base)
    ip == lowp && (ip += 1)
    maxrep = pos_of(ip, base) - lowlimit
    saved1 = 0; saved2 = 0
    rep2 > maxrep && (saved2 = rep2; rep2 = 0)
    rep1 > maxrep && (saved1 = rep1; rep1 = 0)
    kstep = 1 << K_SEARCH_STRENGTH
    GC.@preserve hlong hsmall begin
        hl = pointer(hlong); hs = pointer(hsmall)
        @inbounds while true
            step = 1
            nextstep = ip + kstep
            ip1 = ip + step
            ip1 > ilimit && break
            hl0 = zhash(ip, hllog, 8)
            idxl0 = Int(unsafe_load(hl, hl0 + 1))
            kind = 0              # 1: repcode stored, 2: long match at ip, 3: short match at ip
            cur = 0; hl1 = 0; idxl1 = 0; idxs0 = 0
            while true
                hs0 = zhash(ip, hslog, mls)
                idxs0 = Int(unsafe_load(hs, hs0 + 1))
                cur = pos_of(ip, base)
                unsafe_store!(hl, cur % Int32, hl0 + 1)
                unsafe_store!(hs, cur % Int32, hs0 + 1)
                if rep1 > 0 && load32(ip + 1 - rep1) == load32(ip + 1)
                    kind = 1; break
                end
                hl1 = zhash(ip1, hllog, 8)
                if idxl0 > lowlimit && cur - idxl0 <= window && load64(ptr_of(idxl0, base)) == load64(ip)
                    kind = 2; break
                end
                idxl1 = Int(unsafe_load(hl, hl1 + 1))
                if idxs0 > lowlimit && cur - idxs0 <= window && load32(ptr_of(idxs0, base)) == load32(ip)
                    kind = 3; break
                end
                if ip1 >= nextstep
                    step += 1
                    nextstep += kstep
                end
                ip = ip1
                ip1 += step
                hl0 = hl1
                idxl0 = idxl1
                ip1 <= ilimit || break
            end
            kind == 0 && break
            if kind == 1
                ml = zcount(ip + 5, ip + 5 - rep1, iend) + 4
                ip += 1
                store_seq!(ss, anchor, Int(ip - anchor), rep1, ml)
            else
                if kind == 2
                    m = ptr_of(idxl0, base)
                    ml = zcount(ip + 8, m + 8, iend) + 8
                else
                    m = ptr_of(idxs0, base)
                    ml = zcount(ip + 4, m + 4, iend) + 4
                    if idxl1 > lowlimit && pos_of(ip1, base) - idxl1 <= window && load64(ptr_of(idxl1, base)) == load64(ip1)
                        l1 = zcount(ip1 + 8, ptr_of(idxl1, base) + 8, iend) + 8
                        if l1 > ml
                            ip = ip1; ml = l1; m = ptr_of(idxl1, base)
                        end
                    end
                end
                while ip > anchor && m > lowp && unsafe_load(ip - 1) == unsafe_load(m - 1)
                    ip -= 1; m -= 1; ml += 1
                end
                offset = Int(ip - m)
                rep2 = rep1; rep1 = offset
                step < 4 && unsafe_store!(hl, pos_of(ip1, base) % Int32, hl1 + 1)
                store_seq!(ss, anchor, Int(ip - anchor), offset, ml)
            end
            ip += ml
            anchor = ip
            if ip <= ilimit
                ins = ptr_of(cur + 2, base)
                unsafe_store!(hl, (cur + 2) % Int32, zhash(ins, hllog, 8) + 1)
                unsafe_store!(hl, pos_of(ip - 2, base) % Int32, zhash(ip - 2, hllog, 8) + 1)
                unsafe_store!(hs, (cur + 2) % Int32, zhash(ins, hslog, mls) + 1)
                unsafe_store!(hs, pos_of(ip - 1, base) % Int32, zhash(ip - 1, hslog, mls) + 1)
                while ip <= ilimit && rep2 > 0 && load32(ip) == load32(ip - rep2)
                    rl = zcount(ip + 4, ip + 4 - rep2, iend) + 4
                    rep1, rep2 = rep2, rep1
                    unsafe_store!(hs, pos_of(ip, base) % Int32, zhash(ip, hslog, mls) + 1)
                    unsafe_store!(hl, pos_of(ip, base) % Int32, zhash(ip, hllog, 8) + 1)
                    store_seq!(ss, anchor, 0, rep1, rl)
                    ip += rl
                    anchor = ip
                end
            end
        end
    end
    store_last_literals!(ss, anchor, Int(iend - anchor))
    saved2 = (saved1 != 0 && rep1 != 0) ? saved1 : saved2
    return (rep1 != 0 ? rep1 : saved1), (rep2 != 0 ? rep2 : saved2)
end

# ---------------------------------------------------------------------------
# Attached dictionary ("dictMatchState", as libzstd for small inputs): the
# prepared dictionary's tables are searched in place, read-only, instead of
# being copied into the context. The context's own tables are sized for the
# input and hold only its positions; the dictionary content precedes the
# input in the same buffer (positions 1:dlen), so a dictionary match is an
# ordinary match into earlier data and needs no two-segment counting.
# ---------------------------------------------------------------------------

# libzstd's ZSTD_compressBlock_fast_dictMatchState_generic: one position at a
# time; the repcode is checked at ip + 1, then the own table, then the
# dictionary's. The step grows with the distance from the last match.
#
# One departure (Tuning.dms_far_min4): a 4-byte match further back than `far4`
# is skipped.
function parse_fast_dms!(ss::SeqStore, htab::Vector{Int32}, hlog::Int, dhtab::Vector{Int32}, dhlog::Int,
                         mls::Int, step::Int, base::Ptr{UInt8}, istart::Ptr{UInt8}, iend::Ptr{UInt8},
                         lowlimit::Int, rep1::Int, rep2::Int, window::Int, far4::Int,
                         dhtab2::Vector{Int32}=Int32[])
    ilimit = iend - HASH_READ_SIZE
    anchor = istart
    ip = istart
    lowp = ptr_of(lowlimit, base)
    ip == lowp && (ip += 1)
    maxrep = pos_of(ip, base) - lowlimit
    saved1 = 0; saved2 = 0
    rep2 > maxrep && (saved2 = rep2; rep2 = 0)
    rep1 > maxrep && (saved1 = rep1; rep1 = 0)
    step = max(step, 1)
    two = !isempty(dhtab2)
    GC.@preserve htab dhtab dhtab2 begin
        ht = pointer(htab); dt = pointer(dhtab); dt2 = pointer(dhtab2)
        @inbounds while ip < ilimit
            cur = pos_of(ip, base)
            h = zhash(ip, hlog, mls)
            midx = Int(unsafe_load(ht, h + 1))
            unsafe_store!(ht, cur % Int32, h + 1)
            if rep1 > 0 && load32(ip + 1 - rep1) == load32(ip + 1)
                ml = zcount(ip + 5, ip + 5 - rep1, iend) + 4
                ip += 1
                store_seq!(ss, anchor, Int(ip - anchor), rep1, ml)
            else
                m = 0
                if midx > 0 && cur - midx <= window && load32(ptr_of(midx, base)) == load32(ip)
                    m = midx
                else
                    dh = zhash(ip, dhlog, mls) + 1
                    didx = Int(unsafe_load(dt, dh))
                    if didx >= lowlimit && didx > 0 && cur - didx <= window && load32(ptr_of(didx, base)) == load32(ip)
                        m = didx
                    end
                    if two
                        # the second table's candidate, if it matches longer
                        # (Tuning.dms_fast_two_candidates)
                        d2 = Int(unsafe_load(dt2, dh))
                        if d2 != didx && d2 >= lowlimit && d2 > 0 && cur - d2 <= window &&
                           load32(ptr_of(d2, base)) == load32(ip) &&
                           (m == 0 || zcount(ip + 4, ptr_of(d2, base) + 4, iend) > zcount(ip + 4, ptr_of(m, base) + 4, iend))
                            m = d2
                        end
                    end
                end
                if m == 0
                    ip += ((ip - anchor) >> K_SEARCH_STRENGTH) + step
                    continue
                end
                mp = ptr_of(m, base)
                ml = zcount(ip + 4, mp + 4, iend) + 4
                if ml == 4 && cur - m > far4
                    ip += ((ip - anchor) >> K_SEARCH_STRENGTH) + step
                    continue
                end
                while ip > anchor && mp > lowp && unsafe_load(ip - 1) == unsafe_load(mp - 1)
                    ip -= 1; mp -= 1; ml += 1
                end
                rep2 = rep1; rep1 = Int(ip - mp)
                store_seq!(ss, anchor, Int(ip - anchor), rep1, ml)
            end
            ip += ml
            anchor = ip
            if ip <= ilimit
                p2 = ptr_of(cur + 2, base)
                unsafe_store!(ht, (cur + 2) % Int32, zhash(p2, hlog, mls) + 1)
                unsafe_store!(ht, pos_of(ip - 2, base) % Int32, zhash(ip - 2, hlog, mls) + 1)
                while rep2 > 0 && ip <= ilimit && pos_of(ip, base) - rep2 >= lowlimit && load32(ip) == load32(ip - rep2)
                    rl = zcount(ip + 4, ip + 4 - rep2, iend) + 4
                    rep1, rep2 = rep2, rep1
                    unsafe_store!(ht, pos_of(ip, base) % Int32, zhash(ip, hlog, mls) + 1)
                    store_seq!(ss, anchor, 0, rep1, rl)
                    ip += rl
                    anchor = ip
                end
            end
        end
    end
    store_last_literals!(ss, anchor, Int(iend - anchor))
    saved2 = (saved1 != 0 && rep1 != 0) ? saved1 : saved2
    return (rep1 != 0 ? rep1 : saved1), (rep2 != 0 ? rep2 : saved2)
end

# libzstd's ZSTD_compressBlock_doubleFast_dictMatchState_generic: long (8-byte)
# and short (mls-byte) candidates from the own tables, then the dictionary's;
# a short match is upgraded by a long match at the next position.
function parse_dfast_dms!(ss::SeqStore, hlong::Vector{Int32}, hllog::Int, hsmall::Vector{Int32}, hslog::Int,
                          dlong::Vector{Int32}, dllog::Int, dsmall::Vector{Int32}, dslog::Int,
                          mls::Int, base::Ptr{UInt8}, istart::Ptr{UInt8}, iend::Ptr{UInt8},
                          lowlimit::Int, rep1::Int, rep2::Int, window::Int, far4::Int)
    ilimit = iend - HASH_READ_SIZE
    anchor = istart
    ip = istart
    lowp = ptr_of(lowlimit, base)
    ip == lowp && (ip += 1)
    maxrep = pos_of(ip, base) - lowlimit
    saved1 = 0; saved2 = 0
    rep2 > maxrep && (saved2 = rep2; rep2 = 0)
    rep1 > maxrep && (saved1 = rep1; rep1 = 0)
    # (strictly before cur: after a skipped match, cur + 1 is already in the long table)
    ok(idx, cur) = idx >= lowlimit && idx > 0 && 0 < cur - idx <= window
    GC.@preserve hlong hsmall dlong dsmall begin
        hl = pointer(hlong); hs = pointer(hsmall); dl = pointer(dlong); ds = pointer(dsmall)
        @inbounds while ip < ilimit
            cur = pos_of(ip, base)
            h2 = zhash(ip, hllog, 8); h = zhash(ip, hslog, mls)
            idxl = Int(unsafe_load(hl, h2 + 1)); idxs = Int(unsafe_load(hs, h + 1))
            unsafe_store!(hl, cur % Int32, h2 + 1); unsafe_store!(hs, cur % Int32, h + 1)
            if rep1 > 0 && load32(ip + 1 - rep1) == load32(ip + 1)
                ml = zcount(ip + 5, ip + 5 - rep1, iend) + 4
                ip += 1
                store_seq!(ss, anchor, Int(ip - anchor), rep1, ml)
            else
                m = 0; ml = 0
                # long match: own table, then the dictionary's
                if ok(idxl, cur) && load64(ptr_of(idxl, base)) == load64(ip)
                    m = idxl
                else
                    d = Int(unsafe_load(dl, zhash(ip, dllog, 8) + 1))
                    ok(d, cur) && load64(ptr_of(d, base)) == load64(ip) && (m = d)
                end
                if m != 0
                    ml = zcount(ip + 8, ptr_of(m, base) + 8, iend) + 8
                else
                    # short match, then a long match at ip + 1 may replace it
                    s = 0
                    if ok(idxs, cur) && load32(ptr_of(idxs, base)) == load32(ip)
                        s = idxs
                    else
                        d = Int(unsafe_load(ds, zhash(ip, dslog, mls) + 1))
                        ok(d, cur) && load32(ptr_of(d, base)) == load32(ip) && (s = d)
                    end
                    if s == 0
                        ip += ((ip - anchor) >> K_SEARCH_STRENGTH) + 1
                        continue
                    end
                    ip1 = ip + 1
                    h3 = zhash(ip1, hllog, 8)
                    idxl3 = Int(unsafe_load(hl, h3 + 1))
                    unsafe_store!(hl, (cur + 1) % Int32, h3 + 1)
                    l3 = 0
                    if ok(idxl3, cur + 1) && load64(ptr_of(idxl3, base)) == load64(ip1)
                        l3 = idxl3
                    else
                        d = Int(unsafe_load(dl, zhash(ip1, dllog, 8) + 1))
                        ok(d, cur + 1) && load64(ptr_of(d, base)) == load64(ip1) && (l3 = d)
                    end
                    if l3 != 0
                        ip = ip1; m = l3
                        ml = zcount(ip + 8, ptr_of(m, base) + 8, iend) + 8
                    else
                        m = s
                        ml = zcount(ip + 4, ptr_of(m, base) + 4, iend) + 4
                        if ml == 4 && cur - m > far4
                            ip += ((ip - anchor) >> K_SEARCH_STRENGTH) + 1
                            continue
                        end
                    end
                end
                mp = ptr_of(m, base)
                while ip > anchor && mp > lowp && unsafe_load(ip - 1) == unsafe_load(mp - 1)
                    ip -= 1; mp -= 1; ml += 1
                end
                rep2 = rep1; rep1 = Int(ip - mp)
                store_seq!(ss, anchor, Int(ip - anchor), rep1, ml)
            end
            ip += ml
            anchor = ip
            if ip <= ilimit
                ins = ptr_of(cur + 2, base)
                unsafe_store!(hl, (cur + 2) % Int32, zhash(ins, hllog, 8) + 1)
                unsafe_store!(hl, pos_of(ip - 2, base) % Int32, zhash(ip - 2, hllog, 8) + 1)
                unsafe_store!(hs, (cur + 2) % Int32, zhash(ins, hslog, mls) + 1)
                unsafe_store!(hs, pos_of(ip - 1, base) % Int32, zhash(ip - 1, hslog, mls) + 1)
                while rep2 > 0 && ip <= ilimit && pos_of(ip, base) - rep2 >= lowlimit && load32(ip) == load32(ip - rep2)
                    rl = zcount(ip + 4, ip + 4 - rep2, iend) + 4
                    rep1, rep2 = rep2, rep1
                    unsafe_store!(hs, pos_of(ip, base) % Int32, zhash(ip, hslog, mls) + 1)
                    unsafe_store!(hl, pos_of(ip, base) % Int32, zhash(ip, hllog, 8) + 1)
                    store_seq!(ss, anchor, 0, rep1, rl)
                    ip += rl
                    anchor = ip
                end
            end
        end
    end
    store_last_literals!(ss, anchor, Int(iend - anchor))
    saved2 = (saved1 != 0 && rep1 != 0) ? saved1 : saved2
    return (rep1 != 0 ? rep1 : saved1), (rep2 != 0 ? rep2 : saved2)
end

# Row-based match finder (libzstd's ZSTD_row_*), used by the greedy and lazy
# strategies. The hash table is split into rows of 2^rlog entries; each row
# keeps the most recent positions whose hash falls in it as a ring (newest at
# the row's head), plus a 1-byte tag per entry from the next hash bits. A
# search compares the tags of a whole row at once and only visits entries with
# a matching tag, newest first.
#
# Layout: `htab` holds the positions (2^hash_log entries); `ctab`, read as
# bytes, holds the tags (2^hash_log bytes) followed by one head byte per row.
@inline row_log(p) = min(clamp(p.search_log, 4, 6), p.hash_log)
@inline row_tab_len(p) = ((1 << p.hash_log) + (1 << (p.hash_log - row_log(p)))) >> 2 + 1
@inline is_lazy_family(p) = S_GREEDY <= p.strategy <= S_LAZY2
# libzstd's ZSTD_resolveRowMatchFinderMode: greedy to lazy2 use hash chains
# for windows of at most 16 KiB, rows otherwise (Tuning.small_window_hash_chains)
@inline uses_hc(p, t=tuning()) = is_lazy_family(p) && p.window_log <= 14 && t.small_window_hash_chains
@inline is_row(p) = is_lazy_family(p) && !uses_hc(p)

# llvm.prefetch; Julia 1.11+ (LLVM 16+) uses opaque pointers, 1.10 typed ones

@inline function row_prefetch(pos::Ptr{Int32}, tags::Ptr{UInt8}, rbits::Int, rlog::Int, mls::Int, p::Ptr{UInt8})
    rows = (zhash(p, rbits + 8, mls) >> 8) << rlog
    prefetch(tags + rows)
    prefetch(pos + 4rows)
    return
end

@inline function row_insert!(pos::Ptr{Int32}, tags::Ptr{UInt8}, rbits::Int, rlog::Int, mls::Int,
                             base::Ptr{UInt8}, next::Int, target::Int)
    heads = tags + (1 << (rbits + rlog))
    rmask = (1 << rlog) - 1
    i = next
    while i < target
        i + 8 < target && row_prefetch(pos, tags, rbits, rlog, mls, ptr_of(i + 8, base))
        h = zhash(ptr_of(i, base), rbits + 8, mls)
        row = h >> 8
        hd = (Int(unsafe_load(heads, row + 1)) - 1) & rmask
        unsafe_store!(heads, hd % UInt8, row + 1)
        slot = (row << rlog) + hd + 1
        unsafe_store!(tags, h % UInt8, slot)
        unsafe_store!(pos, i % Int32, slot)
        i += 1
    end
    return
end

# Bit k set iff byte k of x is zero (exact: no carries between bytes).
@inline function zero_bytes(x::UInt64)
    y = (x & 0x7F7F7F7F7F7F7F7F) + 0x7F7F7F7F7F7F7F7F
    return ((~(y | x | 0x7F7F7F7F7F7F7F7F) >> 7) * 0x0102040810204080) >> 56
end

# Bit k set iff tags[k] == tag, for the 2^rlog tags of a row.
@inline function row_tag_mask(tr::Ptr{UInt8}, tag::UInt8, rlog::Int)
    t = UInt64(tag) * 0x0101010101010101
    m = zero_bytes(load64(tr) ⊻ t) | (zero_bytes(load64(tr + 8) ⊻ t) << 8)
    if rlog >= 5
        m |= (zero_bytes(load64(tr + 16) ⊻ t) << 16) | (zero_bytes(load64(tr + 24) ⊻ t) << 24)
        if rlog == 6
            m |= (zero_bytes(load64(tr + 32) ⊻ t) << 32) | (zero_bytes(load64(tr + 40) ⊻ t) << 40) |
                 (zero_bytes(load64(tr + 48) ⊻ t) << 48) | (zero_bytes(load64(tr + 56) ⊻ t) << 56)
        end
    end
    return m
end

# Search one row table (positions `pos`, tags and heads `tags`) for the best
# match at ip, improving on (best, bestoff) with up to `attempts` candidates
# in [lowl, cur). Returns (best, bestoff, attempts left).
@inline function row_search(pos::Ptr{Int32}, tags::Ptr{UInt8}, rbits::Int, rlog::Int, mls::Int,
                            attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                            lowl::Int, cur::Int, best::Int, bestoff::Int, prefetch_next::Bool)
    ilimit = iend - HASH_READ_SIZE
    h = zhash(ip, rbits + 8, mls)
    row = h >> 8
    rows = row << rlog
    nent = 1 << rlog
    hd = Int(unsafe_load(tags + (1 << (rbits + rlog)), row + 1))
    m = row_tag_mask(tags + rows, h % UInt8, rlog)
    prefetch_next && ip + 1 < ilimit && row_prefetch(pos, tags, rbits, rlog, mls, ip + 1)
    # rotate so that bit j is slot (hd + j) mod nent: newest first
    emask = nent == 64 ? typemax(UInt64) : (UInt64(1) << nent) - 1
    m = ((m >> hd) | (m << ((nent - hd) & 63))) & emask
    # first pass: prefetch the candidates' data, so the comparisons below
    # overlap their cache misses (as libzstd's match buffer does)
    mm = m; k = attempts
    while mm != 0 && k > 0
        j = trailing_zeros(mm)
        mm &= mm - 1
        midx = Int(unsafe_load(pos, rows + ((hd + j) & (nent - 1)) + 1))
        if lowl <= midx < cur
            prefetch(ptr_of(midx, base))
            k -= 1
        end
    end
    while m != 0 && attempts > 0
        j = trailing_zeros(m)
        m &= m - 1
        midx = Int(unsafe_load(pos, rows + ((hd + j) & (nent - 1)) + 1))
        (lowl <= midx < cur) || continue
        attempts -= 1
        mp = ptr_of(midx, base)
        if unsafe_load(mp + best) == unsafe_load(ip + best) && load32(mp) == load32(ip)
            l = zcount(ip + 4, mp + 4, iend) + 4
            if l > best
                best = l
                bestoff = cur - midx
                ip + l == iend && (attempts = 0; break)
            end
        end
    end
    return best, bestoff, attempts
end

# Best match at ip via the row table. Returns (length, offset, next).
@inline function row_find_best(pos::Ptr{Int32}, tags::Ptr{UInt8}, rbits::Int, rlog::Int, mls::Int,
                               attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                               lowlimit::Int, next::Int, window::Int=typemax(Int) >> 2)
    cur = pos_of(ip, base)
    row_insert!(pos, tags, rbits, rlog, mls, base, next, cur)
    lowl = max(lowlimit, cur - window, 1)          # the window, from this position
    best, bestoff, _ = row_search(pos, tags, rbits, rlog, mls, attempts, base, ip, iend, lowl, cur, 3, 0, true)
    return (bestoff == 0 ? 0 : best), bestoff, cur
end

# As row_find_best, with an attached dictionary (libzstd's row-hash
# dictMatchState): the attempts left after the own rows search the
# dictionary's row table (`dpos`, `dtags`, its own hash and row logs), read-only.
@inline function row_find_best_dms(pos::Ptr{Int32}, tags::Ptr{UInt8}, rbits::Int, rlog::Int,
                                   dpos::Ptr{Int32}, dtags::Ptr{UInt8}, drbits::Int, drlog::Int, mls::Int,
                                   attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                                   lowlimit::Int, next::Int, window::Int)
    cur = pos_of(ip, base)
    row_insert!(pos, tags, rbits, rlog, mls, base, next, cur)
    lowl = max(lowlimit, cur - window, 1)
    best, bestoff, left = row_search(pos, tags, rbits, rlog, mls, attempts, base, ip, iend, lowl, cur, 3, 0, true)
    if left > 0
        best, bestoff, _ = row_search(dpos, dtags, drbits, drlog, mls, left, base, ip, iend, lowl, cur,
                                      best, bestoff, false)
    end
    return (bestoff == 0 ? 0 : best), bestoff, cur
end

# Hash chains (libzstd's ZSTD_HcFindBestMatch), used by greedy to lazy2 for
# windows of at most 16 KiB (small inputs and dictionaries), as libzstd: the
# hash table holds each hash's latest position and the chain table
# (2^clog entries, indexed by position) the previous position of the same hash.
# Positions [next, cur) are inserted first. Up to `attempts` candidates are
# compared, newest first, until the chain leaves the window or wraps.
@inline function hc_insert!(ht::Ptr{Int32}, ch::Ptr{Int32}, hlog::Int, clog::Int, mls::Int,
                            base::Ptr{UInt8}, next::Int, target::Int)
    cmask = (1 << clog) - 1
    @inbounds for i in next:target-1
        h = zhash(ptr_of(i, base), hlog, mls) + 1
        unsafe_store!(ch, unsafe_load(ht, h), (i & cmask) + 1)
        unsafe_store!(ht, i % Int32, h)
    end
    return
end

# Walk one chain from `m` (positions >= lowl, the chain wrapping below
# `minchain`), improving on (best, bestoff). Returns (best, bestoff, attempts left).
@inline function hc_search(ch::Ptr{Int32}, clog::Int, m::Int, minchain::Int, attempts::Int,
                           base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8}, lowl::Int, cur::Int,
                           best::Int, bestoff::Int)
    cmask = (1 << clog) - 1
    while m >= lowl && attempts > 0
        attempts -= 1
        mp = ptr_of(m, base)
        # only a candidate matching at the current best length can beat it
        if load32(mp + best - 3) == load32(ip + best - 3)
            l = zcount(ip, mp, iend)
            if l > best
                best = l; bestoff = cur - m
                ip + l == iend && return best, bestoff, 0
            end
        end
        m <= minchain && break
        m = Int(unsafe_load(ch, (m & cmask) + 1))
    end
    return best, bestoff, attempts
end

@inline function hc_find_best(ht::Ptr{Int32}, ch::Ptr{Int32}, hlog::Int, clog::Int, mls::Int,
                              attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                              lowlimit::Int, next::Int, window::Int)
    cur = pos_of(ip, base)
    hc_insert!(ht, ch, hlog, clog, mls, base, next, cur)
    lowl = max(lowlimit, cur - window, 1)
    m = Int(unsafe_load(ht, zhash(ip, hlog, mls) + 1))
    best, bestoff, _ = hc_search(ch, clog, m, max(cur - (1 << clog), 0), attempts, base, ip, iend, lowl, cur, 3, 0)
    return (bestoff == 0 ? 0 : best), bestoff, cur
end

# As hc_find_best, with an attached dictionary's chains (dht, dch: its hash
# log dhlog and chain log dclog, holding positions 1..dend) searched in place
# with the attempts left (libzstd's dictMatchState).
@inline function hc_find_best_dms(ht::Ptr{Int32}, ch::Ptr{Int32}, hlog::Int, clog::Int,
                                  dht::Ptr{Int32}, dch::Ptr{Int32}, dhlog::Int, dclog::Int, dend::Int, mls::Int,
                                  attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                                  lowlimit::Int, next::Int, window::Int)
    cur = pos_of(ip, base)
    hc_insert!(ht, ch, hlog, clog, mls, base, next, cur)
    lowl = max(lowlimit, cur - window, 1)
    m = Int(unsafe_load(ht, zhash(ip, hlog, mls) + 1))
    best, bestoff, left = hc_search(ch, clog, m, max(cur - (1 << clog), 0), attempts, base, ip, iend,
                                    max(lowl, dend + 1), cur, 3, 0)
    if left > 0
        d = Int(unsafe_load(dht, zhash(ip, dhlog, mls) + 1))
        best, bestoff, _ = hc_search(dch, dclog, d, max(dend - (1 << dclog), 0), left, base, ip, iend,
                                     lowl, cur, best, bestoff)
    end
    return (bestoff == 0 ? 0 : best), bestoff, cur
end

# The match finder for parse_lazy!: binary tree (:bt), rows (:row) or hash
# chains (:hc), with an attached dictionary searched in place (DMS).
@inline function lazy_find(::Val{K}, ::Val{DMS}, ht::Ptr{Int32}, ch, hlog::Int, rbits::Int, rlog::Int,
                           dpos::Ptr{Int32}, dtags::Ptr{UInt8}, drbits::Int, drlog::Int, dlow::Int, mls::Int,
                           attempts::Int, base::Ptr{UInt8}, ip::Ptr{UInt8}, iend::Ptr{UInt8},
                           lowlimit::Int, next::Int, window::Int) where {K,DMS}
    # (for the tree and chains, dpos/dtags are the dictionary's hash table and
    # tree or chain table, drbits + drlog its hash log and drlog its tree or
    # chain log; rlog is the own tree or chain log; for chains, dlow is the
    # dictionary's last position)
    if K === :bt
        DMS && return bt_find_best_dms(ht, ch, hlog, rlog, dpos, Ptr{Int32}(dtags), drbits + drlog, drlog,
                                       dlow, mls, attempts, base, ip, iend, lowlimit, next, window)
        return bt_find_best(ht, ch, hlog, rlog, mls, attempts, base, ip, iend, lowlimit, next, window)
    elseif K === :hc
        DMS && return hc_find_best_dms(ht, ch, hlog, rlog, dpos, Ptr{Int32}(dtags), drbits + drlog, drlog,
                                       dlow, mls, attempts, base, ip, iend, lowlimit, next, window)
        return hc_find_best(ht, ch, hlog, rlog, mls, attempts, base, ip, iend, lowlimit, next, window)
    end
    DMS && return row_find_best_dms(ht, ch, rbits, rlog, dpos, dtags, drbits, drlog, mls, attempts,
                                    base, ip, iend, lowlimit, next, window)
    return row_find_best(ht, ch, rbits, rlog, mls, attempts, base, ip, iend, lowlimit, next, window)
end

const K_LAZY_SKIPPING_STEP = 8

function parse_lazy!(::Val{K}, ss::SeqStore, htab::Vector{Int32}, hlog::Int, ctab::Vector{Int32}, rlog::Int,
                     mls::Int, attempts::Int, depth::Int, base::Ptr{UInt8},
                     istart::Ptr{UInt8}, iend::Ptr{UInt8}, lowlimit::Int, rep1::Int, rep2::Int,
                     next::Int, window::Int=typemax(Int) >> 2,
                     # attached dictionary: its tables and hash and row/tree/chain logs
                     dms::Val{DMS}=Val(false), dhtab::Vector{Int32}=Int32[], dctab::Vector{Int32}=Int32[],
                     dhlog::Int=0, drlog::Int=0, dlow::Int=0) where {K,DMS}
    ilimit = iend - HASH_READ_SIZE
    anchor = istart
    ip = istart
    ip == base && (ip += 1)
    lowp = ptr_of(max(lowlimit, 1), base)
    rbits = hlog - rlog
    drbits = dhlog - drlog
    GC.@preserve htab ctab dhtab dctab begin
        ht = pointer(htab); ch = K === :row ? Ptr{UInt8}(pointer(ctab)) : pointer(ctab)
        dpos = pointer(dhtab); dtags = Ptr{UInt8}(pointer(dctab))
        while ip < ilimit
            ml = 0; offset = 0; start = ip + 1; isrep = true
            cur = pos_of(ip, base)
            # repcode at ip+1
            if rep1 > 0 && cur + 1 - rep1 >= lowlimit && load32(ip + 1 - rep1) == load32(ip + 1)
                ml = zcount(ip + 5, ip + 5 - rep1, iend) + 4
                offset = rep1
                start = ip + 1
            end
            if !(depth == 0 && ml > 0)
                l2, o2, nxt = lazy_find(Val(K), dms, ht, ch, hlog, rbits, rlog, dpos, dtags, drbits, drlog, dlow, mls,
                                          attempts, base, ip, iend, lowlimit, next, window)
                next = nxt
                if l2 > ml
                    ml = l2; offset = o2; start = ip; isrep = false
                end
            end
            if ml < 4
                step = (Int(ip - anchor) >> K_SEARCH_STRENGTH) + 1
                ip += step
                # long literal runs: stop inserting the skipped positions
                # (libzstd's lazySkipping)
                step > K_LAZY_SKIPPING_STEP && (next = pos_of(ip, base))
                continue
            end
            # lazy evaluation
            if depth >= 1
                while ip < ilimit
                    ip += 1
                    cur2 = pos_of(ip, base)
                    ocost = isrep ? 0 : highbit(offset + 3)
                    if rep1 > 0 && cur2 - rep1 >= lowlimit && load32(ip) == load32(ip - rep1)
                        mlr = zcount(ip + 4, ip + 4 - rep1, iend) + 4
                        gain2 = mlr * 3
                        gain1 = ml * 3 - ocost + 1
                        if gain2 > gain1
                            ml = mlr; offset = rep1; start = ip; isrep = true
                        end
                    end
                    l2, o2, nxt = lazy_find(Val(K), dms, ht, ch, hlog, rbits, rlog, dpos, dtags, drbits, drlog, dlow, mls,
                                          attempts, base, ip, iend, lowlimit, next, window)
                    next = nxt
                    gain2 = l2 * 4 - highbit(o2 + 3)
                    ocost = isrep ? 0 : highbit(offset + 3)
                    gain1 = ml * 4 - ocost + 4
                    if l2 >= 4 && gain2 > gain1
                        ml = l2; offset = o2; start = ip; isrep = false
                        continue
                    end
                    if depth == 2 && ip < ilimit
                        ip += 1
                        cur2 = pos_of(ip, base)
                        ocost = isrep ? 0 : highbit(offset + 3)
                        if rep1 > 0 && cur2 - rep1 >= lowlimit && load32(ip) == load32(ip - rep1)
                            mlr = zcount(ip + 4, ip + 4 - rep1, iend) + 4
                            gain2 = mlr * 4
                            gain1 = ml * 4 - ocost + 1
                            if gain2 > gain1
                                ml = mlr; offset = rep1; start = ip
                            end
                        end
                        l2, o2, nxt = lazy_find(Val(K), dms, ht, ch, hlog, rbits, rlog, dpos, dtags, drbits, drlog, dlow, mls,
                                          attempts, base, ip, iend, lowlimit, next, window)
                        next = nxt
                        gain2 = l2 * 4 - highbit(o2 + 3)
                        ocost = isrep ? 0 : highbit(offset + 3)
                        gain1 = ml * 4 - ocost + 7
                        if l2 >= 4 && gain2 > gain1
                            ml = l2; offset = o2; start = ip; isrep = false
                            continue
                        end
                    end
                    break
                end
            end
            # catch up: extend the match backwards
            if !isrep
                m = start - offset
                while start > anchor && m > lowp && unsafe_load(start - 1) == unsafe_load(m - 1)
                    start -= 1; m -= 1; ml += 1
                end
                rep2 = rep1; rep1 = offset
            end
            store_seq!(ss, anchor, Int(start - anchor), offset, ml)
            ip = start + ml
            anchor = ip
            # immediate repcode with rep2
            while ip <= ilimit && rep2 > 0 && pos_of(ip, base) - rep2 >= lowlimit &&
                  load32(ip) == load32(ip - rep2)
                rl = zcount(ip + 4, ip + 4 - rep2, iend) + 4
                rep1, rep2 = rep2, rep1
                store_seq!(ss, anchor, 0, rep1, rl)
                ip += rl
                anchor = ip
            end
        end
    end
    store_last_literals!(ss, anchor, Int(iend - anchor))
    return rep1, rep2, next
end

include("encoder_opt.jl")
include("presplit.jl")

# ---------------------------------------------------------------------------
# Backward bit writer (BIT_CStream)
# ---------------------------------------------------------------------------

struct BitC
    bits::UInt64
    pos::Int
    ptr::Ptr{UInt8}
end
@inline bitc_add(b::BitC, v::Integer, n::Int) =
    BitC(b.bits | ((UInt64(v) & ((UInt64(1) << (n & 63)) - 1)) << (b.pos & 63)), b.pos + n, b.ptr)
@inline function bitc_flush(b::BitC)
    store64(b.ptr, b.bits)
    nb = b.pos >> 3
    return BitC(nb >= 8 ? UInt64(0) : (b.bits >> ((nb << 3) & 63)), b.pos & 7, b.ptr + nb)
end
@inline function bitc_close(b::BitC, start::Ptr{UInt8})
    b = bitc_flush(bitc_add(b, 1, 1))
    return Int(b.ptr - start) + (b.pos > 0 ? 1 : 0)
end

# ---------------------------------------------------------------------------
# FSE encoding
# ---------------------------------------------------------------------------

mutable struct FSECTable
    al::Int
    maxsym::Int
    norm::Vector{Int16}
    state::Vector{UInt16}
    dnb::Vector{Int32}       # deltaNbBits
    dfs::Vector{Int32}       # deltaFindState
end
FSECTable() = FSECTable(0, 0, zeros(Int16, 256), zeros(UInt16, 4096), zeros(Int32, 256), zeros(Int32, 256))

function build_ctable!(t::FSECTable, norm::AbstractVector{Int16}, maxsym::Int, al::Int,
                       tabsym::Vector{UInt8}, cumul::Vector{Int})
    tsize = 1 << al
    t.al = al
    t.maxsym = maxsym
    copyto!(t.norm, 1, norm, 1, maxsym + 1)
    length(t.state) < tsize && resize!(t.state, tsize)
    length(tabsym) < tsize && resize!(tabsym, tsize)
    high = tsize - 1
    cumul[1] = 0
    @inbounds for u in 1:maxsym+1
        if norm[u] == -1
            cumul[u + 1] = cumul[u] + 1
            tabsym[high + 1] = UInt8(u - 1)
            high -= 1
        else
            cumul[u + 1] = cumul[u] + max(Int(norm[u]), 0)
        end
    end
    step = (tsize >> 1) + (tsize >> 3) + 3
    mask = tsize - 1
    pos = 0
    @inbounds for s in 1:maxsym+1
        for _ in 1:Int(norm[s])
            tabsym[pos + 1] = UInt8(s - 1)
            pos = (pos + step) & mask
            while pos > high
                pos = (pos + step) & mask
            end
        end
    end
    @assert pos == 0
    @inbounds for u in 0:tsize-1
        s = Int(tabsym[u + 1]) + 1
        t.state[cumul[s] + 1] = UInt16(tsize + u)
        cumul[s] += 1
    end
    total = 0
    @inbounds for s in 1:maxsym+1
        p = Int(norm[s])
        if p == 0
            t.dnb[s] = Int32(((al + 1) << 16) - tsize)
        elseif p == -1 || p == 1
            t.dnb[s] = Int32((al << 16) - tsize)
            t.dfs[s] = Int32(total - 1)
            total += 1
        else
            maxbits = al - highbit(p - 1)
            minstate = p << maxbits
            t.dnb[s] = Int32((maxbits << 16) - minstate)
            t.dfs[s] = Int32(total - p)
            total += p
        end
    end
    return t
end

@inline function fse_init_state(t::FSECTable, sym::Int)
    @inbounds begin
        dnb = Int(t.dnb[sym + 1])
        nb = (dnb + (1 << 15)) >> 16
        v = (nb << 16) - dnb
        return Int(t.state[(v >> nb) + Int(t.dfs[sym + 1]) + 1])
    end
end

@inline function fse_encode(b::BitC, v::Int, t::FSECTable, sym::Int)
    @inbounds begin
        nb = (v + Int(t.dnb[sym + 1])) >> 16
        b = bitc_add(b, v, nb)
        return b, Int(t.state[(v >> nb) + Int(t.dfs[sym + 1]) + 1])
    end
end

@inline fse_flush_state(b::BitC, v::Int, t::FSECTable) = bitc_flush(bitc_add(b, v, t.al))

"""Choose an accuracy log (FSE_optimalTableLog)."""
function optimal_table_log(max_log::Int, total::Int, maxsym::Int)
    maxbits_src = highbit(total - 1) - 2
    minbits = min(highbit(total - 1) + 1, highbit(max(maxsym, 1)) + 2)
    tl = max_log
    maxbits_src < tl && (tl = maxbits_src)
    minbits > tl && (tl = minbits)
    return clamp(tl, 5, 12)
end

"""
Normalize `counts[1:maxsym+1]` (sum `total`, at least two nonzero) to sum to
`2^al`. Low-frequency symbols get the "less than 1" probability -1.
"""
function normalize_counts!(norm::Vector{Int16}, counts::Vector{Int}, total::Int, maxsym::Int, al::Int)
    tsize = 1 << al
    low = total >> al
    remaining = tsize
    largest = 0; largestp = 0
    @inbounds for s in 1:maxsym+1
        c = counts[s]
        if c == 0
            norm[s] = 0
        elseif c <= low
            norm[s] = -1
            remaining -= 1
        else
            p = max(1, round(Int, c * tsize / total, RoundDown))
            # round up when the fractional part is large (as the reference's rtbTable)
            frac = c * tsize / total - p
            if p < 8 && frac > 0.5
                p += 1
            end
            norm[s] = Int16(p)
            remaining -= p
            if p > largestp
                largestp = p; largest = s
            end
        end
    end
    if remaining == 0
        return norm
    end
    if remaining > 0 || -remaining < (largestp >> 1)
        norm[largest] += Int16(remaining)
        return norm
    end
    # Too much to take from the largest: shave the biggest probabilities one by one.
    while remaining < 0
        bi = 0; bp = 1
        @inbounds for s in 1:maxsym+1
            if norm[s] > bp
                bp = Int(norm[s]); bi = s
            end
        end
        bi == 0 && error("FSE normalization failed")
        norm[bi] -= Int16(1)
        remaining += 1
    end
    return norm
end

@inline function fse_hdr_put(dst::Vector{UInt8}, pos::Int, bits::UInt64, nbits::Int, v::Int, n::Int)
    bits |= UInt64(v) << nbits
    nbits += n
    while nbits >= 8
        @inbounds dst[pos] = bits % UInt8
        pos += 1
        bits >>= 8
        nbits -= 8
    end
    return bits, nbits, pos
end

"""Write an FSE table description (normalized counts) at dst[pos]. Returns new pos."""
function write_fse_header!(dst::Vector{UInt8}, pos::Int, norm::Vector{Int16}, maxsym::Int, al::Int)
    bits = UInt64(0); nbits = 0
    # (a plain function: a closure assigning to `pos` would box it)
    bits, nbits, pos = fse_hdr_put(dst, pos, bits, nbits, al - 5, 4)
    remaining = 1 << al
    s = 1
    @inbounds while remaining > 0 && s <= maxsym + 1
        prob = Int(norm[s])
        max_value = remaining + 1
        nb = 64 - leading_zeros(UInt64(max_value))
        lower = nb - 1
        threshold = (1 << nb) - max_value - 1
        val = prob + 1
        if val < threshold
            bits, nbits, pos = fse_hdr_put(dst, pos, bits, nbits, val, lower)
        elseif val < (1 << lower)
            bits, nbits, pos = fse_hdr_put(dst, pos, bits, nbits, val, nb)             # top bit 0
        else
            bits, nbits, pos = fse_hdr_put(dst, pos, bits, nbits, val - (1 << lower) + threshold + (1 << lower), nb)
        end
        remaining -= prob == -1 ? 1 : prob
        s += 1
        if prob == 0
            run = 0
            while s <= maxsym + 1 && norm[s] == 0
                run += 1; s += 1
            end
            while true
                c = min(run, 3)
                bits, nbits, pos = fse_hdr_put(dst, pos, bits, nbits, c, 2)
                run -= c
                c < 3 && break
            end
        end
    end
    if nbits > 0
        dst[pos] = bits % UInt8
        pos += 1
    end
    return pos
end

# log2 of normalized counts (at most 2^9: LL_MAX_AL/ML_MAX_AL), for fse_cost
const LOG2_NORM = [log2(p) for p in 1:1 << 9]
@inline log2norm(p::Int) = p <= length(LOG2_NORM) ? (@inbounds LOG2_NORM[p]) : log2(p)

"""Approximate cost in bits of coding `counts` with `norm` (Inf if a symbol is missing)."""
function fse_cost(counts::Vector{Int}, maxsym::Int, norm::AbstractVector{Int16}, nmax::Int, al::Int)
    cost = 0.0
    @inbounds for s in 1:maxsym+1
        c = counts[s]
        c == 0 && continue
        s > nmax + 1 && return Inf
        p = Int(norm[s])
        p == 0 && return Inf
        p == -1 && (p = 1)
        cost += c * (al - log2norm(p))
    end
    return cost
end

# ---------------------------------------------------------------------------
# Huffman encoding
# ---------------------------------------------------------------------------

mutable struct HufCTable
    maxsym::Int
    tl::Int
    nbits::Vector{UInt8}
    code::Vector{UInt16}
    nper::Vector{Int}       # huf_codes! scratch
    valper::Vector{Int}
end
HufCTable() = HufCTable(-1, 0, zeros(UInt8, 256), zeros(UInt16, 256), zeros(Int, 16), zeros(Int, 16))

"""Huffman code lengths for `counts[1:maxsym+1]`, limited to `maxbits`."""
function huf_lengths!(lens::Vector{UInt8}, counts::Vector{Int}, maxsym::Int, maxbits::Int,
                      syms::Vector{Int}, freq::Vector{Int}, parent::Vector{Int})
    fill!(lens, 0x00)
    n = 0
    @inbounds for s in 1:maxsym+1
        if counts[s] > 0
            n += 1
            syms[n] = s
        end
    end
    # sort by count, ties by symbol (packed keys: same order as a stable sort)
    @inbounds for i in 1:n
        freq[i] = (counts[syms[i]] << 9) | (syms[i] - 1)
    end
    sort!(view(freq, 1:n))
    # Two-queue Huffman construction. Nodes 1..n are leaves (sorted), n+1.. internal.
    @inbounds for i in 1:n
        k = freq[i]
        syms[i] = (k & 511) + 1
        freq[i] = k >> 9
    end
    leaf = 1; node = n + 1; nint = n
    @inbounds for _ in 1:n-1
        a = 0; b = 0
        for k in 1:2
            if leaf <= n && (node > nint || freq[leaf] <= freq[node])
                x = leaf; leaf += 1
            else
                x = node; node += 1
            end
            k == 1 ? (a = x) : (b = x)
        end
        nint += 1
        freq[nint] = freq[a] + freq[b]
        parent[a] = nint; parent[b] = nint
    end
    # depths: root = nint has depth 0
    depth = freq  # reuse storage
    @inbounds depth[nint] = 0
    @inbounds for i in nint-1:-1:1
        depth[i] = depth[parent[i]] + 1
    end
    # `parent` is no longer needed: build the lengths there (no allocation)
    lengths = view(parent, 1:maxsym+1)
    fill!(lengths, 0)
    @inbounds for i in 1:n
        lengths[syms[i]] = depth[i]
    end
    limit_lengths!(lengths, maxbits)
    @inbounds for s in 1:maxsym+1
        lens[s] = UInt8(lengths[s])
    end
    return maximum(lengths)
end

"""Limit code lengths to `maxbits` while keeping the prefix code complete."""
function limit_lengths!(lengths::AbstractVector{Int}, maxbits::Int)
    any(>(maxbits), lengths) || return lengths
    for i in eachindex(lengths)
        lengths[i] > maxbits && (lengths[i] = maxbits)
    end
    avail = 1 << maxbits
    used = sum(l > 0 ? 1 << (maxbits - l) : 0 for l in lengths)
    # Over-subscribed: lengthen the longest codes that are still below maxbits
    # (cheapest in expected bits for rare symbols).
    while used > avail
        bi = 0; bl = 0
        for i in eachindex(lengths)
            l = lengths[i]
            if 0 < l < maxbits && l > bl
                bl = l; bi = i
            end
        end
        bi == 0 && break
        used -= 1 << (maxbits - bl)
        lengths[bi] = bl + 1
        used += 1 << (maxbits - bl - 1)
    end
    # Under-subscribed: shorten the longest codes to fill the gap exactly.
    while used < avail
        gap = avail - used
        bi = 0; bl = 1
        for i in eachindex(lengths)
            l = lengths[i]
            if l > bl && (1 << (maxbits - l)) <= gap
                bl = l; bi = i
            end
        end
        bi == 0 && break
        used += 1 << (maxbits - bl)
        lengths[bi] = bl - 1
    end
    return lengths
end

"""Assign canonical codes (longest codes first, symbols ascending) as the decoder expects."""
function huf_codes!(t::HufCTable, lens::Vector{UInt8}, maxsym::Int, tl::Int)
    t.maxsym = maxsym
    t.tl = tl
    nper = t.nper; fill!(nper, 0)
    @inbounds for s in 1:maxsym+1
        l = Int(lens[s])
        l > 0 && (nper[l + 1] += 1)
    end
    valper = t.valper; fill!(valper, 0)
    v = 0
    @inbounds for l in tl:-1:1
        valper[l + 1] = v
        v += nper[l + 1]
        v >>= 1
    end
    @inbounds for s in 1:256
        l = s <= maxsym + 1 ? Int(lens[s]) : 0
        t.nbits[s] = UInt8(l)
        if l > 0
            t.code[s] = UInt16(valper[l + 1])
            valper[l + 1] += 1
        end
    end
    return t
end

"""Huffman-encode `src[0:n-1]` as one bitstream at dst. Returns compressed size."""
function huf_encode_stream(dst::Ptr{UInt8}, src::Ptr{UInt8}, n::Int, t::HufCTable)
    nbits = t.nbits; code = t.code
    b = BitC(UInt64(0), 0, dst)
    GC.@preserve nbits code begin
        nb = pointer(nbits); cd = pointer(code)
        i = n
        # Encode from the end; 4 symbols (<= 44 bits) per flush.
        r = n & 3
        while r > 0
            s = Int(unsafe_load(src, i)) + 1
            b = bitc_add(b, unsafe_load(cd, s), Int(unsafe_load(nb, s)))
            i -= 1; r -= 1
        end
        b = bitc_flush(b)
        while i > 0
            s = Int(unsafe_load(src, i)) + 1
            b = BitC(b.bits | (UInt64(unsafe_load(cd, s)) << (b.pos & 63)), b.pos + Int(unsafe_load(nb, s)), b.ptr)
            s = Int(unsafe_load(src, i - 1)) + 1
            b = BitC(b.bits | (UInt64(unsafe_load(cd, s)) << (b.pos & 63)), b.pos + Int(unsafe_load(nb, s)), b.ptr)
            s = Int(unsafe_load(src, i - 2)) + 1
            b = BitC(b.bits | (UInt64(unsafe_load(cd, s)) << (b.pos & 63)), b.pos + Int(unsafe_load(nb, s)), b.ptr)
            s = Int(unsafe_load(src, i - 3)) + 1
            b = BitC(b.bits | (UInt64(unsafe_load(cd, s)) << (b.pos & 63)), b.pos + Int(unsafe_load(nb, s)), b.ptr)
            b = bitc_flush(b)
            i -= 4
        end
    end
    return bitc_close(b, dst)
end

"""Estimated encoded size in bytes of the literals with table t (Inf if a symbol is missing)."""
function huf_cost(counts::Vector{Int}, maxsym::Int, t::HufCTable)
    t.maxsym < 0 && return typemax(Int)
    bits = 0
    @inbounds for s in 1:maxsym+1
        c = counts[s]
        c == 0 && continue
        (s > t.maxsym + 1 || t.nbits[s] == 0) && return typemax(Int)
        bits += c * Int(t.nbits[s])
    end
    return bits >> 3
end

include("postsplit.jl")

# ---------------------------------------------------------------------------
# Compression context
# ---------------------------------------------------------------------------

"""
    CompressionContext()

Reusable compression state (match-finder tables, entropy tables, scratch
buffers). Not thread-safe; use one per task.
"""
const OUT_SCRATCH_MAX = 1 << 26     # 64 MiB
const SRC_SCRATCH_MAX = 1 << 20     # dictionary + input kept in a context (one-shot)

mutable struct CompressionContext
    params::CParams
    level::Int
    htab::Vector{Int32}
    ctab::Vector{Int32}       # chain table (lazy) or short hash table (dfast)
    next_to_update::Int
    prep1::Int                # parser repeat-offset guesses
    prep2::Int
    rep::NTuple{3,Int}        # exact decoder repeat offsets
    ss::SeqStore
    # sequence coding scratch
    llc::Vector{UInt8}
    mlc::Vector{UInt8}
    ofc::Vector{UInt8}
    ofv::Vector{UInt32}
    counts::Vector{Int}
    norm::Vector{Int16}
    tabsym::Vector{UInt8}
    cumul::Vector{Int}
    # entropy tables: current and previous-block (for repeat modes)
    ll_t::FSECTable; ml_t::FSECTable; of_t::FSECTable
    ll_prev::FSECTable; ml_prev::FSECTable; of_prev::FSECTable
    ll_prev_ok::Bool; ml_prev_ok::Bool; of_prev_ok::Bool
    ll_def::FSECTable; ml_def::FSECTable; of_def::FSECTable
    huf::HufCTable
    huf_prev::HufCTable
    huf_prev_ok::Bool
    # libzstd's HUF_repeat_valid: the previous table is a dictionary's that
    # codes every byte value, and no block has built a table since
    huf_prev_valid::Bool
    lens::Vector{UInt8}
    hsyms::Vector{Int}; hfreq::Vector{Int}; hparent::Vector{Int}
    wnorm::Vector{Int16}; wt::FSECTable; wcounts::Vector{Int}; weights::Vector{UInt8}
    # output scratch
    blk::Vector{UInt8}
    tmp::Vector{UInt8}
    opt::OptState
    savings::Int              # input minus output bytes so far in the frame (block splitting)
    fp_past::Vector{Int}      # block-splitter fingerprints
    fp_new::Vector{Int}
    fp_mid::Vector{Int}
    split::Union{Nothing,SplitState}   # post-splitting scratch, created on first use
    target_block::Int         # target compressed block size (0: none)
    counts4::Vector{Int32}    # interleaved histogram scratch
    outbuf::Vector{UInt8}     # one-shot output scratch (see OUT_SCRATCH_MAX)
    # attached prepared dictionary (small inputs): its tables are searched in
    # place (see parse_fast_dms!, row_find_best_dms), with their own hash logs;
    # for the row strategies dctab holds the tags and dclog is the row log; for
    # btlazy2 dctab is the binary tree, dclog its log, and positions <= dlow
    # may have been overwritten in it
    attached::Bool
    dhtab::Vector{Int32}; dhlog::Int
    dhtab2::Vector{Int32}     # fast: the dictionary's second hash table (empty: none)
    dctab::Vector{Int32}; dclog::Int
    dlow::Int
    # one-shot input buffer [dictionary content | input], kept with the content
    # of `srcdict` in place so a call with the same dictionary copies only its input
    srcbuf::Vector{UInt8}
    srcdict::Vector{UInt8}
    # the encoder tuning, read when the frame starts (reset_context!)
    tuning::Tuning
    # greedy to lazy2 search hash chains (cc.ctab: 2^chain_log positions), not rows
    hc::Bool
end

function default_ctable(norm, al, tabsym, cumul)
    t = FSECTable()
    build_ctable!(t, norm, length(norm) - 1, al, tabsym, cumul)
    return t
end

function CompressionContext()
    tabsym = zeros(UInt8, 4096); cumul = zeros(Int, 258)
    CompressionContext(LEVEL_TABLE[4], 3, Int32[], Int32[], 1, 1, 4, (1, 4, 8), SeqStore(),
        zeros(UInt8, BLOCK_SIZE_MAX ÷ 3 + 2), zeros(UInt8, BLOCK_SIZE_MAX ÷ 3 + 2),
        zeros(UInt8, BLOCK_SIZE_MAX ÷ 3 + 2), zeros(UInt32, BLOCK_SIZE_MAX ÷ 3 + 2),
        zeros(Int, 256), zeros(Int16, 256), tabsym, cumul,
        FSECTable(), FSECTable(), FSECTable(), FSECTable(), FSECTable(), FSECTable(),
        false, false, false,
        default_ctable(LL_DEFAULT_NORM, 6, tabsym, cumul),
        default_ctable(ML_DEFAULT_NORM, 6, tabsym, cumul),
        default_ctable(OF_DEFAULT_NORM, 5, tabsym, cumul),
        HufCTable(), HufCTable(), false, false,
        zeros(UInt8, 256), zeros(Int, 256), zeros(Int, 512), zeros(Int, 512),
        zeros(Int16, 16), FSECTable(), zeros(Int, 16), zeros(UInt8, 256),
        zeros(UInt8, 1024), zeros(UInt8, 1024), OptState(), 0, zeros(Int, 1024), zeros(Int, 1024),
        zeros(Int, 256), nothing, 0, zeros(Int32, 4 * 64), UInt8[],
        false, Int32[], 0, Int32[], Int32[], 0, 0, UInt8[], UInt8[], tuning(), false)
end

function reset_context!(cc::CompressionContext, p::CParams, level::Int; clear::Bool=true,
                        h3log::Int=min(HASHLOG3_MAX, p.window_log), hc::Bool=uses_hc(p))
    cc.params = p
    cc.level = level
    cc.tuning = tuning()
    cc.hc = hc
    hsize = 1 << p.hash_log
    length(cc.htab) != hsize && resize!(cc.htab, hsize)
    clear && fill!(cc.htab, Int32(0))
    if p.strategy == S_DFAST || p.strategy >= S_GREEDY
        csize = is_lazy_family(p) && !hc ? row_tab_len(p) : 1 << p.chain_log
        length(cc.ctab) != csize && resize!(cc.ctab, csize)
        clear && fill!(cc.ctab, Int32(0))
    end
    cc.next_to_update = 1
    cc.prep1, cc.prep2 = 1, 4
    cc.rep = (1, 4, 8)
    cc.ll_prev_ok = cc.ml_prev_ok = cc.of_prev_ok = false
    cc.huf_prev_ok = false
    cc.huf_prev_valid = false
    cc.opt.have_stats = false
    # 3-byte hash table for the optimal parser with minMatch 3 (ZSTD_hashLog3)
    o = cc.opt
    if p.strategy >= S_BTOPT && p.min_match == 3
        o.h3log = h3log
        length(o.h3) != 1 << o.h3log && resize!(o.h3, 1 << o.h3log)
        fill!(o.h3, Int32(0))
    else
        empty!(o.h3); o.h3log = 0
    end
    cc.savings = 0
    cc.target_block = 0
    cc.attached = false
    return cc
end

norm_log(norm::Vector{Int16}) = highbit(sum(x -> x == -1 ? 1 : Int(x), norm))

"""Start a frame that uses `dict`: repeat offsets and entropy tables come from it."""
function apply_dict_entropy!(cc::CompressionContext, dict::ZstandardDictionary)
    cc.rep = dict.rep_offsets
    cc.prep1, cc.prep2 = dict.rep_offsets[1], dict.rep_offsets[2]
    has_entropy(dict) || return cc
    for (t, norm) in ((cc.ll_prev, dict.ll_norm), (cc.ml_prev, dict.ml_norm), (cc.of_prev, dict.of_norm))
        build_ctable!(t, norm, length(norm) - 1, norm_log(norm), cc.tabsym, cc.cumul)
    end
    cc.ll_prev_ok = cc.ml_prev_ok = cc.of_prev_ok = true
    ws = dict.huf_weights
    tl = dict.huf_log
    lens = cc.lens
    fill!(lens, 0x00)
    for i in eachindex(ws)
        ws[i] > 0 && (lens[i] = UInt8(tl + 1 - ws[i]))
    end
    huf_codes!(cc.huf_prev, lens, length(ws) - 1, tl)
    cc.huf_prev_ok = true
    cc.huf_prev_valid = length(ws) == 256 && all(>(0), ws)
    return cc
end

"""Insert dictionary positions [1, n) of `base` into the match-finder tables."""
load_dict!(cc::CompressionContext, base::Ptr{UInt8}, n::Int) = load_history!(cc, base, 1, n + 1)

"""Insert history positions [from, to) of `base` into the match-finder tables."""
function load_history!(cc::CompressionContext, base::Ptr{UInt8}, from::Int, to::Int)
    p = cc.params
    to - from < HASH_READ_SIZE + 1 && return cc
    last = to - 1 - HASH_READ_SIZE
    mls = clamp(p.min_match, 4, 7)
    cc.next_to_update = from
    if p.strategy == S_FAST
        @inbounds for i in from:last
            cc.htab[zhash(ptr_of(i, base), p.hash_log, mls) + 1] = i % Int32
        end
    elseif p.strategy == S_DFAST
        @inbounds for i in from:last
            cc.htab[zhash(ptr_of(i, base), p.hash_log, 8) + 1] = i % Int32
            cc.ctab[zhash(ptr_of(i, base), p.chain_log, mls) + 1] = i % Int32
        end
    end
    # hash-chain strategies insert lazily from next_to_update = 1
    return cc
end

# ---------------------------------------------------------------------------
# Literals section
# ---------------------------------------------------------------------------

function write_raw_literals!(dst::Vector{UInt8}, pos::Int, src::Ptr{UInt8}, n::Int)
    if n < 32
        dst[pos] = UInt8(n << 3); pos += 1
    elseif n < 4096
        dst[pos] = UInt8(0x04 | ((n & 0x0F) << 4)); dst[pos+1] = UInt8(n >> 4); pos += 2
    else
        dst[pos] = UInt8(0x0C | ((n & 0x0F) << 4)); dst[pos+1] = UInt8((n >> 4) & 0xFF)
        dst[pos+2] = UInt8(n >> 12); pos += 3
    end
    GC.@preserve dst unsafe_copyto!(pointer(dst, pos), src, n)
    return pos + n
end

function write_rle_literals!(dst::Vector{UInt8}, pos::Int, byte::UInt8, n::Int)
    if n < 32
        dst[pos] = UInt8(0x01 | (n << 3)); pos += 1
    elseif n < 4096
        dst[pos] = UInt8(0x05 | ((n & 0x0F) << 4)); dst[pos+1] = UInt8(n >> 4); pos += 2
    else
        dst[pos] = UInt8(0x0D | ((n & 0x0F) << 4)); dst[pos+1] = UInt8((n >> 4) & 0xFF)
        dst[pos+2] = UInt8(n >> 12); pos += 3
    end
    dst[pos] = byte
    return pos + 1
end

"""Write the Huffman tree description for `t` to dst[pos]. Returns new pos, or 0 if not representable."""
function write_huf_tree!(cc::CompressionContext, dst::Vector{UInt8}, pos::Int, t::HufCTable)
    maxsym = t.maxsym
    tl = t.tl
    ws = cc.weights
    nw = maxsym     # weights for symbols 0..maxsym-1; the last one is implied
    @inbounds for s in 1:nw
        l = Int(t.nbits[s])
        ws[s] = l == 0 ? 0x00 : UInt8(tl + 1 - l)
    end
    # Try FSE-compressed weights
    wc = cc.wcounts
    fill!(wc, 0)
    maxw = 0
    @inbounds for s in 1:nw
        w = Int(ws[s]); wc[w + 1] += 1; maxw = max(maxw, w)
    end
    fse_pos = 0
    if nw >= 2 && maximum(view(wc, 1:maxw+1)) < nw && maximum(view(wc, 1:maxw+1)) > 1
        al = optimal_table_log(6, nw, maxw)
        normalize_counts!(cc.wnorm, wc, nw, maxw, al)
        build_ctable!(cc.wt, cc.wnorm, maxw, al, cc.tabsym, cc.cumul)
        start = pos
        hp = write_fse_header!(dst, pos + 1, cc.wnorm, maxw, al)
        # two interleaved states, encoded backwards
        GC.@preserve dst begin
            p0 = pointer(dst, hp)
            b = BitC(UInt64(0), 0, p0)
            wt = cc.wt
            i = nw
            if isodd(nw)
                s1 = fse_init_state(wt, Int(ws[i])); i -= 1
                s2 = fse_init_state(wt, Int(ws[i])); i -= 1
                b, s1 = fse_encode(b, s1, wt, Int(ws[i])); i -= 1
                b = bitc_flush(b)
            else
                s2 = fse_init_state(wt, Int(ws[i])); i -= 1
                s1 = fse_init_state(wt, Int(ws[i])); i -= 1
            end
            while i > 0
                b, s2 = fse_encode(b, s2, wt, Int(ws[i])); i -= 1
                b, s1 = fse_encode(b, s1, wt, Int(ws[i])); i -= 1
                b = bitc_flush(b)
            end
            b = fse_flush_state(b, s2, wt)
            b = fse_flush_state(b, s1, wt)
            sz = bitc_close(b, p0)
        end
        csize = hp - start - 1 + sz
        if csize < 128 && (maxsym > 128 || csize < (nw + 1) >> 1)
            dst[start] = UInt8(csize)
            fse_pos = start + 1 + csize
        end
    end
    fse_pos > 0 && return fse_pos
    maxsym > 128 && return 0
    dst[pos] = UInt8(127 + nw); pos += 1
    @inbounds for i in 1:2:nw
        hi = ws[i]
        lo = i + 1 <= nw ? ws[i + 1] : 0x00
        dst[pos] = (hi << 4) | lo; pos += 1
    end
    return pos
end

function write_compressed_lit_header!(dst::Vector{UInt8}, pos::Int, ltype::Int, single::Bool,
                                      regen::Int, csize::Int)
    if single || (regen < 1024 && csize < 1024)
        sf = single ? 0 : 1
        h = ltype | (sf << 2) | (regen << 4) | (csize << 14)
        dst[pos] = h % UInt8; dst[pos+1] = (h >> 8) % UInt8; dst[pos+2] = (h >> 16) % UInt8
        return pos + 3
    elseif regen < 16384 && csize < 16384
        h = ltype | (2 << 2) | (regen << 4) | (csize << 18)
        for k in 0:3; dst[pos+k] = (h >> (8k)) % UInt8; end
        return pos + 4
    else
        h = ltype | (3 << 2) | (regen << 4) | (csize << 22)
        for k in 0:4; dst[pos+k] = (h >> (8k)) % UInt8; end
        return pos + 5
    end
end

"""Encode literals into dst[pos]. Returns new pos."""
function encode_literals!(cc::CompressionContext, dst::Vector{UInt8}, pos::Int, lit::Vector{UInt8}, n::Int)
    GC.@preserve lit begin
        lp = pointer(lit)
        # As libzstd (ZSTD_literalsCompressionIsDisabled): the accelerated fast
        # levels (negative levels, or fast with a target length) store literals raw.
        cc.params.strategy == S_FAST && cc.params.target_length > 0 && return write_raw_literals!(dst, pos, lp, n)
        # Very small literal runs are not worth a table.
        if n <= 63 && !cc.huf_prev_ok
            n > 0 && all(==(lit[1]), view(lit, 1:n)) && n > 2 && return write_rle_literals!(dst, pos, lit[1], n)
            return write_raw_literals!(dst, pos, lp, n)
        end
        n == 0 && return write_raw_literals!(dst, pos, lp, 0)
        counts = cc.counts
        fill!(counts, 0)
        @inbounds for i in 1:n
            counts[Int(lit[i]) + 1] += 1
        end
        maxsym = 255
        while counts[maxsym + 1] == 0; maxsym -= 1; end
        largest = maximum(counts)
        largest == n && return write_rle_literals!(dst, pos, lit[1], n)
        # libzstd's HUF_flags_preferRepeat: below lazy, up to 1 KiB of literals
        # (at least 6, ZSTD_minLiteralsToCompress with a valid table) reuse the
        # previous table (the dictionary's, at a frame's start) whenever it
        # codes every literal present, before the flatness heuristic and
        # without trying a new table; the minimum gain still applies below.
        prefer = cc.params.strategy < S_LAZY && 6 <= n <= 1024 && cc.huf_prev_ok &&
                 huf_cost(counts, maxsym, cc.huf_prev) < typemax(Int)
        !prefer && largest <= (n >> 7) + 4 && return write_raw_literals!(dst, pos, lp, n)
        # ZSTD_minGain: compressed literals must save this much (less for btultra/btultra2)
        strat = Int(cc.params.strategy) + 1                 # libzstd's numbering
        min_gain = (n >> (strat >= 8 ? strat - 1 : 6)) + 2
        # one stream below 256 literals, or below 1 KiB (a 3-byte header) while
        # the previous table is a dictionary's valid one, whichever table codes
        # them (libzstd's ZSTD_compressLiterals): saves the 6-byte jump table
        # and three streams' padding on small records
        single = n < 256 || (cc.huf_prev_valid && n < 1024)
        hs = single || n < 1024 ? 3 : (n < 16384 ? 4 : 5)
        tmp = cc.tmp
        if prefer
            treeless = true
            t = cc.huf_prev
            tpos = 1
            length(tmp) < (11n >> 3) + 1024 && resize!(tmp, (11n >> 3) + 1024)
        else
            # Option A: reuse previous table (treeless)
            reuse_cost = cc.huf_prev_ok ? huf_cost(counts, maxsym, cc.huf_prev) : typemax(Int)
            # Option B: new table. For btultra and stronger, as libzstd's
            # HUF_flags_optimalDepth, try each maximum code length and keep the one
            # with the smallest description plus encoded size.
            maxbits = HUF_MAX_BITS
            if cc.params.strategy >= S_BTULTRA
                nsym = count(>(0), view(counts, 1:maxsym+1))
                best_total = typemax(Int)
                for mb in max(highbit(max(nsym - 1, 1)) + 1, 5):HUF_MAX_BITS
                    t0 = huf_lengths!(cc.lens, counts, maxsym, mb, cc.hsyms, cc.hfreq, cc.hparent)
                    huf_codes!(cc.huf, cc.lens, maxsym, t0)
                    hdr = write_huf_tree!(cc, tmp, 1, cc.huf) - 1
                    hdr < 0 && continue
                    total = huf_cost(counts, maxsym, cc.huf) + hdr
                    if total < best_total
                        best_total = total; maxbits = mb
                    end
                end
            end
            tl = huf_lengths!(cc.lens, counts, maxsym, maxbits, cc.hsyms, cc.hfreq, cc.hparent)
            huf_codes!(cc.huf, cc.lens, maxsym, tl)
            new_cost = huf_cost(counts, maxsym, cc.huf)
            # Huffman output can exceed n (codes up to 11 bits) before the raw fallback.
            length(tmp) < (11n >> 3) + 1024 && resize!(tmp, (11n >> 3) + 1024)
            # reuse the previous table when it costs no more than a new one with its
            # description (HUF_compress_internal: oldSize <= hSize + newSize)
            hdr = write_huf_tree!(cc, tmp, 1, cc.huf) - 1
            hdr < 0 && (hdr = typemax(Int) >> 2)
            treeless = reuse_cost < typemax(Int) && (reuse_cost <= new_cost + hdr || hdr + 12 >= n)
            t = treeless ? cc.huf_prev : cc.huf
            tpos = 1
            if !treeless
                tpos = write_huf_tree!(cc, tmp, 1, t)
                tpos == 0 && return write_raw_literals!(dst, pos, lp, n)
            end
        end
        GC.@preserve tmp begin
            q = pointer(tmp)
            if single
                sz = huf_encode_stream(q + tpos - 1, lp, n, t)
                tpos += sz
            else
                seg = (n + 3) >> 2
                jt = tpos
                tpos += 6
                s1 = huf_encode_stream(q + tpos - 1, lp, seg, t); tpos += s1
                s2 = huf_encode_stream(q + tpos - 1, lp + seg, seg, t); tpos += s2
                s3 = huf_encode_stream(q + tpos - 1, lp + 2seg, seg, t); tpos += s3
                s4 = huf_encode_stream(q + tpos - 1, lp + 3seg, n - 3seg, t); tpos += s4
                (s1 > 0xFFFF || s2 > 0xFFFF || s3 > 0xFFFF) && return write_raw_literals!(dst, pos, lp, n)
                tmp[jt] = s1 % UInt8; tmp[jt+1] = (s1 >> 8) % UInt8
                tmp[jt+2] = s2 % UInt8; tmp[jt+3] = (s2 >> 8) % UInt8
                tmp[jt+4] = s3 % UInt8; tmp[jt+5] = (s3 >> 8) % UInt8
            end
        end
        csize = tpos - 1
        if csize >= n - min_gain || csize >= (1 << 18)
            return write_raw_literals!(dst, pos, lp, n)
        end
        pos = write_compressed_lit_header!(dst, pos, treeless ? 3 : 2, single, n, csize)
        copyto!(dst, pos, tmp, 1, csize)
        if !treeless
            # this table becomes the reference for the next block
            cc.huf, cc.huf_prev = cc.huf_prev, cc.huf
            cc.huf_prev_ok = true
            cc.huf_prev_valid = false
        end
        return pos + csize
    end
end

# ---------------------------------------------------------------------------
# Sequences section
# ---------------------------------------------------------------------------

const LL_CODE = UInt8[searchsortedlast(LL_BASE, i) - 1 for i in 0:63]
const ML_CODE = UInt8[searchsortedlast(ML_BASE, i + 3) - 1 for i in 0:127]

@inline ll_code(ll::Int) = ll < 64 ? Int(@inbounds LL_CODE[ll + 1]) : highbit(ll) + 19
@inline ml_code(mlbase::Int) = mlbase < 128 ? Int(@inbounds ML_CODE[mlbase + 1]) : highbit(mlbase) + 36

const MODE_PREDEF = 0
const MODE_RLE = 1
const MODE_FSE = 2
const MODE_REPEAT = 3

"""
Histogram of the first `n` codes (values `0:maxcode`) into `counts`, using four
interleaved tables so runs of one code do not serialize on the increments
(as libzstd's HIST_count).
"""
function count_codes!(counts::Vector{Int}, c4::Vector{Int32}, codes::Vector{UInt8}, n::Int, maxcode::Int)
    w = maxcode + 1
    fill!(view(c4, 1:4w), Int32(0))
    GC.@preserve c4 codes begin
        pc = pointer(c4); pk = pointer(codes)
        i = 1
        @inbounds while i + 3 <= n
            a = Int(unsafe_load(pk, i)); b = Int(unsafe_load(pk, i + 1))
            c = Int(unsafe_load(pk, i + 2)); d = Int(unsafe_load(pk, i + 3))
            unsafe_store!(pc, unsafe_load(pc, a + 1) + Int32(1), a + 1)
            unsafe_store!(pc, unsafe_load(pc, w + b + 1) + Int32(1), w + b + 1)
            unsafe_store!(pc, unsafe_load(pc, 2w + c + 1) + Int32(1), 2w + c + 1)
            unsafe_store!(pc, unsafe_load(pc, 3w + d + 1) + Int32(1), 3w + d + 1)
            i += 4
        end
        @inbounds while i <= n
            a = Int(unsafe_load(pk, i))
            unsafe_store!(pc, unsafe_load(pc, a + 1) + Int32(1), a + 1)
            i += 1
        end
    end
    @inbounds for s in 1:w
        counts[s] = Int(c4[s]) + Int(c4[w + s]) + Int(c4[2w + s]) + Int(c4[3w + s])
    end
    return counts
end

"""Pick the coding mode for one sequence field and prepare its CTable."""
function select_mode!(cc::CompressionContext, codes::Vector{UInt8}, nseq::Int, maxcode::Int,
                      max_al::Int, cur::FSECTable, prev::FSECTable, prev_ok::Bool,
                      def::FSECTable, def_al::Int, dst::Vector{UInt8}, pos::Int)
    counts = cc.counts
    count_codes!(counts, cc.counts4, codes, nseq, maxcode)
    maxsym = maxcode
    while maxsym > 0 && counts[maxsym + 1] == 0; maxsym -= 1; end
    largest = maximum(view(counts, 1:maxsym+1))
    if largest == nseq
        dst[pos] = UInt8(maxsym)
        rle = cur
        rle.al = 0
        rle.maxsym = maxsym
        return MODE_RLE, rle, pos + 1
    end
    if cc.params.strategy <= S_GREEDY
        # libzstd's ZSTD_selectEncodingType for strategies below lazy: no cost
        # estimates. Repeat a valid previous table for up to 1000 sequences,
        # use the predefined table for few sequences or a flat distribution,
        # and otherwise build a new table.
        if prev_ok && nseq < 1000 && fse_cost(counts, maxsym, prev.norm, prev.maxsym, prev.al) < Inf
            return MODE_REPEAT, prev, pos
        end
        dyn_min = ((1 << def_al) * (10 - (Int(cc.params.strategy) + 1))) >> 3
        if nseq < dyn_min || largest < nseq >> (def_al - 1)
            return MODE_PREDEF, def, pos
        end
        al = optimal_table_log(max_al, nseq, maxsym)
        normalize_counts!(cc.norm, counts, nseq, maxsym, al)
        build_ctable!(cur, cc.norm, maxsym, al, cc.tabsym, cc.cumul)
        pos = write_fse_header!(dst, pos, cc.norm, maxsym, al)
        return MODE_FSE, cur, pos
    end
    predef_cost = fse_cost(counts, maxsym, def.norm, def.maxsym, def_al)
    repeat_cost = prev_ok ? fse_cost(counts, maxsym, prev.norm, prev.maxsym, prev.al) : Inf
    fse_c = Inf
    al = 0
    if nseq >= 8
        al = optimal_table_log(max_al, nseq, maxsym)
        normalize_counts!(cc.norm, counts, nseq, maxsym, al)
        hdr = write_fse_header!(cc.tmp, 1, cc.norm, maxsym, al) - 1
        fse_c = fse_cost(counts, maxsym, cc.norm, maxsym, al) + 8 * hdr
    end
    best = min(predef_cost, repeat_cost, fse_c)
    if best == fse_c && fse_c < Inf
        build_ctable!(cur, cc.norm, maxsym, al, cc.tabsym, cc.cumul)
        pos = write_fse_header!(dst, pos, cc.norm, maxsym, al)
        return MODE_FSE, cur, pos
    elseif best == repeat_cost && repeat_cost < predef_cost
        return MODE_REPEAT, prev, pos
    else
        return MODE_PREDEF, def, pos
    end
end

"""Encode the sequences section into dst[pos]. Returns new pos."""
function encode_sequences!(cc::CompressionContext, dst::Vector{UInt8}, pos::Int)
    ss = cc.ss
    nseq = ss.nseq
    if nseq < 128
        dst[pos] = UInt8(nseq); pos += 1
    elseif nseq < 0x7F00
        dst[pos] = UInt8((nseq >> 8) + 128); dst[pos+1] = UInt8(nseq & 0xFF); pos += 2
    else
        dst[pos] = 0xFF; v = nseq - 0x7F00
        dst[pos+1] = UInt8(v & 0xFF); dst[pos+2] = UInt8(v >> 8); pos += 3
    end
    nseq == 0 && return pos
    # Compute codes and offset values (tracking the decoder's repeat offsets)
    r1, r2, r3 = cc.rep
    llc = cc.llc; mlc = cc.mlc; ofc = cc.ofc; ofv = cc.ofv
    @inbounds for i in 1:nseq
        ll = Int(ss.ll[i]); off = Int(ss.off[i])
        llc[i] = ll_code(ll) % UInt8
        mlc[i] = ml_code(Int(ss.ml[i]) - MIN_MATCH) % UInt8
        if ll > 0
            v = off == r1 ? 1 : off == r2 ? 2 : off == r3 ? 3 : off + 3
        else
            v = off == r2 ? 1 : off == r3 ? 2 : off == r1 - 1 ? 3 : off + 3
        end
        # update repeat offsets exactly as the decoder will
        if v > 3
            r3 = r2; r2 = r1; r1 = off
        else
            idx = v + (ll == 0)
            if idx == 2
                r2 = r1; r1 = off
            elseif idx == 3
                r3 = r2; r2 = r1; r1 = off
            elseif idx == 4
                r3 = r2; r2 = r1; r1 = off
            end
        end
        ofv[i] = v % UInt32
        ofc[i] = highbit(v) % UInt8
    end
    cc.rep = (r1, r2, r3)
    modes_pos = pos
    pos += 1
    llm, llt, pos = select_mode!(cc, llc, nseq, 35, LL_MAX_AL, cc.ll_t, cc.ll_prev, cc.ll_prev_ok, cc.ll_def, 6, dst, pos)
    ofm, oft, pos = select_mode!(cc, ofc, nseq, 31, OF_MAX_AL, cc.of_t, cc.of_prev, cc.of_prev_ok, cc.of_def, 5, dst, pos)
    mlm, mlt, pos = select_mode!(cc, mlc, nseq, 52, ML_MAX_AL, cc.ml_t, cc.ml_prev, cc.ml_prev_ok, cc.ml_def, 6, dst, pos)
    dst[modes_pos] = UInt8((llm << 6) | (ofm << 4) | (mlm << 2))
    # Bitstream (sequences encoded last to first)
    need = pos + 16 * nseq + 64
    length(dst) < need && resize!(dst, need)
    GC.@preserve dst ss llt oft mlt begin
        start = pointer(dst, pos)
        b = BitC(UInt64(0), 0, start)
        n = nseq
        llrle = llm == MODE_RLE; mlrle = mlm == MODE_RLE; ofrle = ofm == MODE_RLE
        @inbounds begin
            sml = mlrle ? 0 : fse_init_state(mlt, Int(mlc[n]))
            sof = ofrle ? 0 : fse_init_state(oft, Int(ofc[n]))
            sll = llrle ? 0 : fse_init_state(llt, Int(llc[n]))
            lc = Int(llc[n]); mc = Int(mlc[n]); oc = Int(ofc[n])
            b = bitc_add(b, Int(ss.ll[n]) - Int(LL_BASE[lc + 1]), Int(LL_BITS[lc + 1]))
            b = bitc_add(b, Int(ss.ml[n]) - Int(ML_BASE[mc + 1]), Int(ML_BITS[mc + 1]))
            b = bitc_flush(b)
            b = bitc_add(b, ofv[n], oc)
            b = bitc_flush(b)
            # Raw pointers: stores into the output through pointers would otherwise
            # force the table fields to be reloaded on every iteration.
            GC.@preserve llc mlc ofc ofv llt mlt oft begin
                pllc = pointer(llc); pmlc = pointer(mlc); pofc = pointer(ofc); pofv = pointer(ofv)
                pll = pointer(ss.ll); pml = pointer(ss.ml)
                lst = pointer(llt.state); ldn = pointer(llt.dnb); ldf = pointer(llt.dfs)
                mst = pointer(mlt.state); mdn = pointer(mlt.dnb); mdf = pointer(mlt.dfs)
                ost = pointer(oft.state); odn = pointer(oft.dnb); odf = pointer(oft.dfs)
                pllb = pointer(LL_BITS); pllbase = pointer(LL_BASE); pmlb = pointer(ML_BITS); pmlbase = pointer(ML_BASE)
                for i in n-1:-1:1
                    lc = Int(unsafe_load(pllc, i)); mc = Int(unsafe_load(pmlc, i)); oc = Int(unsafe_load(pofc, i))
                    if !ofrle
                        nb = (sof + Int(unsafe_load(odn, oc + 1))) >> 16
                        b = bitc_add(b, sof, nb)
                        sof = Int(unsafe_load(ost, (sof >> nb) + Int(unsafe_load(odf, oc + 1)) + 1))
                    end
                    if !mlrle
                        nb = (sml + Int(unsafe_load(mdn, mc + 1))) >> 16
                        b = bitc_add(b, sml, nb)
                        sml = Int(unsafe_load(mst, (sml >> nb) + Int(unsafe_load(mdf, mc + 1)) + 1))
                    end
                    if !llrle
                        nb = (sll + Int(unsafe_load(ldn, lc + 1))) >> 16
                        b = bitc_add(b, sll, nb)
                        sll = Int(unsafe_load(lst, (sll >> nb) + Int(unsafe_load(ldf, lc + 1)) + 1))
                    end
                    # at most 7 + 26 bits pending here
                    llb = Int(unsafe_load(pllb, lc + 1)); mlb = Int(unsafe_load(pmlb, mc + 1))
                    b.pos + llb + mlb > 63 && (b = bitc_flush(b))
                    b = bitc_add(b, Int(unsafe_load(pll, i)) - Int(unsafe_load(pllbase, lc + 1)), llb)
                    b = bitc_add(b, Int(unsafe_load(pml, i)) - Int(unsafe_load(pmlbase, mc + 1)), mlb)
                    b.pos + oc > 63 && (b = bitc_flush(b))
                    b = bitc_add(b, Int(unsafe_load(pofv, i)), oc)
                    b = bitc_flush(b)
                end
            end
            mlrle || (b = fse_flush_state(b, sml, mlt))
            ofrle || (b = fse_flush_state(b, sof, oft))
            llrle || (b = fse_flush_state(b, sll, llt))
        end
        sz = bitc_close(b, start)
    end
    # Tables used now become the "previous" tables for repeat mode.
    llm == MODE_FSE && ((cc.ll_t, cc.ll_prev) = (cc.ll_prev, cc.ll_t); cc.ll_prev_ok = true)
    ofm == MODE_FSE && ((cc.of_t, cc.of_prev) = (cc.of_prev, cc.of_t); cc.of_prev_ok = true)
    mlm == MODE_FSE && ((cc.ml_t, cc.ml_prev) = (cc.ml_prev, cc.ml_t); cc.ml_prev_ok = true)
    llm == MODE_PREDEF && (copy_ctable!(cc.ll_prev, cc.ll_def); cc.ll_prev_ok = true)
    ofm == MODE_PREDEF && (copy_ctable!(cc.of_prev, cc.of_def); cc.of_prev_ok = true)
    mlm == MODE_PREDEF && (copy_ctable!(cc.ml_prev, cc.ml_def); cc.ml_prev_ok = true)
    llm == MODE_RLE && (cc.ll_prev_ok = false)
    ofm == MODE_RLE && (cc.of_prev_ok = false)
    mlm == MODE_RLE && (cc.ml_prev_ok = false)
    return pos + sz
end

function copy_ctable!(dst::FSECTable, src::FSECTable)
    dst.al = src.al; dst.maxsym = src.maxsym
    copyto!(dst.norm, src.norm)
    length(dst.state) < length(src.state) && resize!(dst.state, length(src.state))
    copyto!(dst.state, 1, src.state, 1, 1 << src.al)
    copyto!(dst.dnb, src.dnb); copyto!(dst.dfs, src.dfs)
    return dst
end

# ---------------------------------------------------------------------------
# Blocks and frames
# ---------------------------------------------------------------------------

include("ldm.jl")

struct EntropySnapshot
    rep::NTuple{3,Int}
    ll_ok::Bool; ml_ok::Bool; of_ok::Bool; huf_ok::Bool
end

function write_block_header!(out::Vector{UInt8}, pos::Int, last::Bool, btype::Int, size::Int)
    h = Int(last) | (btype << 1) | (size << 3)
    out[pos] = h % UInt8; out[pos+1] = (h >> 8) % UInt8; out[pos+2] = (h >> 16) % UInt8
    return pos + 3
end

const PREDEF_THRESHOLD = 1024

# btultra2 (ZSTD_initStats_ultra): on the first block of a frame with no
# history, a first pass only seeds the optimal parser's statistics; its
# sequences and table entries are then forgotten.
function seed_stats_ultra!(cc::CompressionContext, base::Ptr{UInt8}, bstart::Ptr{UInt8}, bend::Ptr{UInt8})
    if cc.params.strategy == S_BTULTRA2 && !cc.opt.have_stats && pos_of(bstart, base) == 1 &&
       bend - bstart > PREDEF_THRESHOLD
        parse_range!(cc, base, bstart, bend, true)
        cc.ss.nlit = 0; cc.ss.nseq = 0
        fill!(cc.htab, Int32(0)); fill!(cc.ctab, Int32(0)); fill!(cc.opt.h3, Int32(0))
        cc.next_to_update = 1
    end
    return
end

# Optimal parser, first block of a frame whose dictionary has entropy tables:
# start the statistics from those tables, as libzstd's ZSTD_rescaleFreqs does
# when the Huffman table is valid ("presumed generated by dictionary"):
# frequency 2^(scale - bits) for each symbol's code length (1 if absent).
function seed_stats_dict!(cc::CompressionContext)
    o = cc.opt
    h = cc.huf_prev
    @inbounds for lit in 0:255
        b = lit <= h.maxsym ? Int(h.nbits[lit + 1]) : 0
        o.litf[lit + 1] = b > 0 ? 1 << max(11 - b, 0) : 1
    end
    for (f, t) in ((o.llf, cc.ll_prev), (o.mlf, cc.ml_prev), (o.off_f, cc.of_prev))
        @inbounds for s in 0:length(f)-1
            # FSE_getMaxNbBits: the most bits a symbol can cost in the table
            b = s <= t.maxsym ? (Int(t.dnb[s + 1]) + 0xFFFF) >> 16 : 0
            f[s + 1] = b > 0 ? 1 << max(10 - b, 0) : 1
        end
    end
    o.have_stats = true
    return cc
end

function parse_block!(cc::CompressionContext, base::Ptr{UInt8}, bstart::Ptr{UInt8}, bend::Ptr{UInt8})
    cc.ss.nlit = 0; cc.ss.nseq = 0
    if cc.params.strategy >= S_BTOPT && !cc.opt.have_stats && cc.huf_prev_ok &&
       cc.ll_prev_ok && cc.ml_prev_ok && cc.of_prev_ok
        seed_stats_dict!(cc)
    end
    seed_stats_ultra!(cc, base, bstart, bend)
    parse_range!(cc, base, bstart, bend, true)
end

"""
Parse [bstart, bend) and append its sequences (and trailing literals) to the
sequence store. `first` marks the first range of a block (the optimal parser
refreshes its statistics then).
"""
function parse_range!(cc::CompressionContext, base::Ptr{UInt8}, bstart::Ptr{UInt8}, bend::Ptr{UInt8},
                      first::Bool)
    p = cc.params
    ss = cc.ss
    ss.wlimit = bend - 32
    window = 1 << p.window_log
    # matches may reach `window` bytes back from each position (checked per
    # position); none can reach before this
    lowlimit = max(1, pos_of(bstart, base) - window)
    if p.strategy <= S_DFAST && !cc.tuning.window_per_position
        # libzstd's fast parsers: one bound for the whole block, from its end
        lowlimit = max(lowlimit, pos_of(bend, base) - window)
    end
    n = Int(bend - bstart)
    if n < HASH_READ_SIZE + 4
        store_last_literals!(ss, bstart, n)
        return
    end
    mls = clamp(p.min_match, 4, 7)
    if cc.attached && p.strategy == S_FAST
        cc.prep1, cc.prep2 = parse_fast_dms!(ss, cc.htab, p.hash_log, cc.dhtab, cc.dhlog, mls,
                                             p.target_length, base, bstart, bend, lowlimit,
                                             cc.prep1, cc.prep2, window, cc.tuning.dms_far_min4, cc.dhtab2)
    elseif cc.attached && p.strategy == S_DFAST
        cc.prep1, cc.prep2 = parse_dfast_dms!(ss, cc.htab, p.hash_log, cc.ctab, p.chain_log,
                                              cc.dhtab, cc.dhlog, cc.dctab, cc.dclog, mls,
                                              base, bstart, bend, lowlimit, cc.prep1, cc.prep2, window,
                                              cc.tuning.dms_far_min4)
    elseif p.strategy == S_FAST
        step = p.target_length + 1
        cc.prep1, cc.prep2 = parse_fast!(ss, cc.htab, p.hash_log, mls, step, base, bstart, bend,
                                         lowlimit, cc.prep1, cc.prep2, window)
    elseif p.strategy == S_DFAST
        cc.prep1, cc.prep2 = parse_dfast!(ss, cc.htab, p.hash_log, cc.ctab, p.chain_log, mls,
                                          base, bstart, bend, lowlimit, cc.prep1, cc.prep2, window)
    elseif p.strategy >= S_BTOPT && cc.attached
        cc.next_to_update = max(cc.next_to_update, lowlimit)
        cc.next_to_update = parse_opt!(ss, cc.opt, cc.htab, p.hash_log, cc.ctab, p.chain_log,
            clamp(p.min_match, 3, 4), 1 << p.search_log, max(p.target_length, 8), p.strategy >= S_BTULTRA,
            base, bstart, bend, lowlimit, cc.rep, cc.next_to_update, first, window,
            Val(true), cc.dhtab, cc.dctab, cc.dhlog, cc.dclog, cc.dlow)
    elseif p.strategy >= S_BTOPT
        cc.next_to_update = max(cc.next_to_update, lowlimit)
        cc.next_to_update = parse_opt!(ss, cc.opt, cc.htab, p.hash_log, cc.ctab, p.chain_log,
            clamp(p.min_match, 3, 4), 1 << p.search_log, max(p.target_length, 8), p.strategy >= S_BTULTRA,
            base, bstart, bend, lowlimit, cc.rep, cc.next_to_update, first, window)
    else
        depth = p.strategy == S_GREEDY ? 0 : p.strategy == S_LAZY ? 1 : 2
        mls = clamp(p.min_match, 4, 6)
        cc.next_to_update = max(cc.next_to_update, lowlimit)
        if p.strategy == S_BTLAZY2 && cc.attached
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:bt), ss, cc.htab, p.hash_log, cc.ctab,
                p.chain_log - 1, mls, 1 << p.search_log, depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window,
                Val(true), cc.dhtab, cc.dctab, cc.dhlog, cc.dclog, cc.dlow)
        elseif p.strategy == S_BTLAZY2
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:bt), ss, cc.htab, p.hash_log, cc.ctab,
                p.chain_log - 1, mls, 1 << p.search_log, depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window)
        elseif cc.hc && cc.attached
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:hc), ss, cc.htab, p.hash_log, cc.ctab,
                p.chain_log, mls, 1 << p.search_log, depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window,
                Val(true), cc.dhtab, cc.dctab, cc.dhlog, cc.dclog, cc.dlow)
        elseif cc.hc
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:hc), ss, cc.htab, p.hash_log, cc.ctab,
                p.chain_log, mls, 1 << p.search_log, depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window)
        elseif cc.attached
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:row), ss, cc.htab, p.hash_log, cc.ctab,
                row_log(p), mls, 1 << min(p.search_log, row_log(p)), depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window,
                Val(true), cc.dhtab, cc.dctab, cc.dhlog, cc.dclog)
        else
            cc.prep1, cc.prep2, cc.next_to_update = parse_lazy!(Val(:row), ss, cc.htab, p.hash_log, cc.ctab,
                row_log(p), mls, 1 << min(p.search_log, row_log(p)), depth, base, bstart, bend,
                lowlimit, cc.prep1, cc.prep2, cc.next_to_update, window)
        end
    end
    return
end

"""Compress one block into out[pos]. Returns new pos."""
function compress_block!(cc::CompressionContext, out::Vector{UInt8}, pos::Int, base::Ptr{UInt8},
                         bstart::Ptr{UInt8}, bend::Ptr{UInt8}, last::Bool,
                         ldm::Union{Nothing,LdmCursor}=nothing)
    newpos = compress_block_body!(cc, out, pos, base, bstart, bend, last, ldm)
    cc.savings += Int(bend - bstart) - (newpos - pos)
    return newpos
end

function compress_block_body!(cc::CompressionContext, out::Vector{UInt8}, pos::Int, base::Ptr{UInt8},
                              bstart::Ptr{UInt8}, bend::Ptr{UInt8}, last::Bool,
                              ldm::Union{Nothing,LdmCursor})
    n = Int(bend - bstart)
    # RLE block
    if n > 0
        b0 = unsafe_load(bstart)
        isrle = true
        for i in 1:n-1
            if unsafe_load(bstart, i + 1) != b0
                isrle = false; break
            end
        end
        if isrle && n > 3
            pos = write_block_header!(out, pos, last, 1, n)
            out[pos] = b0
            # keep the match finder's view consistent
            ldm === nothing ? parse_block!(cc, base, bstart, bend) : parse_block_ldm!(cc, base, bstart, bend, ldm)
            return pos + 1
        end
    end
    ldm === nothing ? parse_block!(cc, base, bstart, bend) : parse_block_ldm!(cc, base, bstart, bend, ldm)
    if cc.target_block > 0
        p2 = emit_target_blocks!(cc, out, pos, bstart, n, last, cc.target_block)
        p2 != 0 && return p2
    elseif cc.params.strategy >= S_BTOPT && cc.params.window_log >= 17
        cc.split === nothing && (cc.split = SplitState())
        p2 = emit_split_block!(cc, out, pos, bstart, n, last)
        p2 != 0 && return p2
    end
    return emit_parsed_block!(cc, out, pos, bstart, n, last)
end

"""Encode the parsed sequences in cc.ss for source [bstart, bstart+n) as one block."""
function emit_parsed_block!(cc::CompressionContext, out::Vector{UInt8}, pos::Int,
                            bstart::Ptr{UInt8}, n::Int, last::Bool)
    snap = EntropySnapshot(cc.rep, cc.ll_prev_ok, cc.ml_prev_ok, cc.of_prev_ok, cc.huf_prev_ok)
    blk = cc.blk
    need = 2n + 1024
    length(blk) < need && resize!(blk, need)
    q = encode_literals!(cc, blk, 1, cc.ss.lit, cc.ss.nlit)
    q = encode_sequences!(cc, blk, q)
    csize = q - 1
    # A block split into parts (postsplit.jl) writes a 3-byte header per part,
    # more than the callers' per-block reservation allows for when many parts
    # fall back to raw, so make room here.
    need = pos + 3 + min(n, csize)
    length(out) < need && resize!(out, max(need, length(out) + length(out) >> 1))
    if csize >= n || csize > BLOCK_SIZE_MAX
        # raw block; the decoder's entropy state does not change
        cc.rep = snap.rep
        cc.ll_prev_ok = snap.ll_ok; cc.ml_prev_ok = snap.ml_ok; cc.of_prev_ok = snap.of_ok
        cc.huf_prev_ok = snap.huf_ok
        # A table swapped in during this block is no longer known to the decoder.
        cc.huf_prev_ok = false; cc.ll_prev_ok = false; cc.ml_prev_ok = false; cc.of_prev_ok = false
        cc.huf_prev_valid = false
        pos = write_block_header!(out, pos, last, 0, n)
        GC.@preserve out unsafe_copyto!(pointer(out, pos), bstart, n)
        return pos + n
    end
    pos = write_block_header!(out, pos, last, 2, csize)
    copyto!(out, pos, blk, 1, csize)
    return pos + csize
end

"""
Write a frame header. `src_size < 0` means unknown (no Frame_Content_Size);
`dict_id == 0` omits the dictionary ID.
"""
function write_frame_header!(out::Vector{UInt8}, pos::Int, src_size::Int, window_log::Int,
                             checksum::Bool, dict_id::UInt32=UInt32(0), fo::FrameOptions=DEFAULT_FRAME)
    if !fo.magicless
        for k in 0:3
            out[pos + k] = (MAGIC_NUMBER >> (8k)) % UInt8
        end
        pos += 4
    end
    fo.content_size || (src_size = -1)
    fo.dict_id || (dict_id = UInt32(0))
    window = 1 << window_log
    known = src_size >= 0
    single = known && src_size <= window
    if !known
        fcs_code = 0
    else
        fcs_code = src_size < 256 ? 0 : src_size < 65536 + 256 ? 1 : src_size <= 0xFFFFFFFF ? 2 : 3
        (fcs_code == 0 && !single) && (fcs_code = 1)
    end
    did_code = dict_id == 0 ? 0 : dict_id < 256 ? 1 : dict_id < 65536 ? 2 : 3
    fd = (fcs_code << 6) | (Int(single) << 5) | (Int(checksum) << 2) | did_code
    out[pos] = UInt8(fd); pos += 1
    if !single
        out[pos] = UInt8((window_log - 10) << 3); pos += 1
    end
    nd = (0, 1, 2, 4)[did_code + 1]
    for k in 0:nd-1
        out[pos + k] = (dict_id >> (8k)) % UInt8
    end
    pos += nd
    if known
        v = fcs_code == 1 ? src_size - 256 : src_size
        nb = (1, 2, 4, 8)[fcs_code + 1]
        for k in 0:nb-1
            out[pos + k] = (v >> (8k)) % UInt8
        end
        pos += nb
    end
    return pos
end

include("prepared.jl")

"""
The dictionary `content` followed by `data`, as one buffer: the content is
history preceding the data. Small inputs reuse the context's buffer, which
keeps the content in place from one call to the next.
"""
function dict_source!(cc::CompressionContext, content::Vector{UInt8}, data::AbstractVector{UInt8})
    dlen = length(content); n = length(data)
    if dlen + n <= SRC_SCRATCH_MAX
        src = cc.srcbuf
        if cc.srcdict !== content || length(src) < dlen
            resize!(src, dlen + n)
            copyto!(src, 1, content, 1, dlen)
            cc.srcdict = content
        else
            resize!(src, dlen + n)
        end
    else
        src = Vector{UInt8}(undef, dlen + n)
        copyto!(src, 1, content, 1, dlen)
    end
    copyto!(src, dlen + 1, data, firstindex(data), n)
    return src
end

"""
    compress_frame!(cc, data, level; checksum=false) -> Vector{UInt8}

Compress `data` as a single Zstandard frame.
"""
function compress_frame!(cc::CompressionContext, data::AbstractVector{UInt8}, level::Integer;
                         checksum::Bool=false,
                         dict::Union{Nothing,ZstandardDictionary,PreparedDictionary}=nothing,
                         long::Bool=false, params::ParameterOverrides=NO_OVERRIDES,
                         dest::Union{Nothing,Vector{UInt8}}=nothing, frame::FrameOptions=DEFAULT_FRAME)
    prepared = nothing
    if dict isa PreparedDictionary
        level = dict.level
        prepared = (!long && use_prepared(dict, length(data), level, params)) ? dict : nothing
        params = dict.overrides
        dict = dict.dict
    end
    n = length(data)
    dlen = dict === nothing ? 0 : length(dict.content)
    if dlen > 0
        src = dict_source!(cc, dict.content, data)
    else
        src = data isa Vector{UInt8} ? data : Vector{UInt8}(data)
    end
    p = compression_parameters(level, n + dlen, params)
    if long
        # long-distance matching uses a 128 MiB window (as `zstd --long`)
        src_log = max(10, 64 - leading_zeros(UInt64(max(n + dlen - 1, 1))))
        wlog = max(p.window_log, min(LDM_WINDOW_LOG, src_log))
        p = CParams(wlog, p.chain_log, p.hash_log, p.search_log, p.min_match, p.target_length, p.strategy)
    end
    if prepared !== nothing
        p = prepared.params
        use_prepared!(cc, prepared, n)
    else
        reset_context!(cc, p, Int(level))
        dict === nothing || apply_dict_entropy!(cc, dict)
    end
    bound = n + (n >> 7) + 64 + 3 * (n ÷ BLOCK_SIZE_MAX + 1)
    # Compress into the context's scratch buffer (reused across calls, up to
    # OUT_SCRATCH_MAX) and copy out the exact result: allocating the worst-case
    # size on every call costs more in GC than the copy.
    # (`dest`: write into the caller's vector instead, resized to the frame)
    scratch = dest === nothing && bound <= OUT_SCRATCH_MAX
    if dest !== nothing
        out = dest
        length(out) < bound && resize!(out, bound)
    elseif scratch
        length(cc.outbuf) < bound && resize!(cc.outbuf, bound)
        out = cc.outbuf
    else
        out = Vector{UInt8}(undef, bound)
    end
    pos = write_frame_header!(out, 1, n, p.window_log, checksum, dict === nothing ? UInt32(0) : dict.id, frame)
    cc.target_block = frame.target_block_size
    GC.@preserve src begin
        base = pointer(src)
        dlen > 0 && prepared === nothing && load_dict!(cc, base, dlen)
        ldm = nothing
        if long && n >= 1 << 16
            ldm = ldm_sequences(base, dlen + 1, dlen + n, 1 << p.window_log, ldm_min_match(p),
                                ldm_hash_log(p), 1)   # dictionary content indexed too
        end
        bmax = block_size(p)
        if n == 0
            pos = write_block_header!(out, pos, true, 0, 0)
        else
            off = dlen
            while off < dlen + n
                bn = next_block_size(cc, base + off, dlen + n - off, bmax)
                last = off + bn == dlen + n
                length(out) < pos + bn + 16 && resize!(out, pos + bn + 1024)
                pos = compress_block!(cc, out, pos, base, base + off, base + off + bn, last, ldm)
                off += bn
            end
        end
    end
    if checksum
        h = dlen > 0 ? content_checksum(view(src, dlen+1:dlen+n)) : content_checksum(src)
        length(out) < pos + 4 && resize!(out, pos + 4)
        for k in 0:3
            out[pos + k] = (h >> (8k)) % UInt8
        end
        pos += 4
    end
    scratch && return out[1:pos-1]
    resize!(out, pos - 1)
    return out
end

# ---------------------------------------------------------------------------
# Multithreaded compression (one frame, independent jobs with overlapping history)
# ---------------------------------------------------------------------------

"""
    mt_layout(n, level) -> (params, job_size, overlap)

Job layout for multithreaded compression of `n` bytes, after libzstd's
defaults: jobs of four windows (at least 1 MiB), each loading part of the
preceding data as history (libzstd's overlapLog: window/8 for fast..lazy,
window/4 for lazy2 and btlazy2, window/2 for btopt and btultra, the whole
window for btultra2).
"""
function mt_job_layout(p::CParams)
    window = 1 << p.window_log
    job = max(1 << 20, 4window)          # libzstd: jobLog = max(20, windowLog + 2)
    overlap = window >> (p.strategy >= S_BTULTRA2 ? 0 : p.strategy >= S_BTOPT ? 1 :
                         p.strategy >= S_LAZY2 ? 2 : 3)
    return job, overlap
end

function mt_layout(n::Int, level::Integer, ov::ParameterOverrides=NO_OVERRIDES)
    p = compression_parameters(level, n, ov)
    window = 1 << p.window_log
    job = max(1 << 20, 4window)          # libzstd: jobLog = max(20, windowLog + 2)
    # libzstd's default overlapLog: 9 for btultra2, 8 btopt/btultra, 7 lazy2/btlazy2, 6 otherwise
    overlap = window >> (p.strategy >= S_BTULTRA2 ? 0 : p.strategy >= S_BTOPT ? 1 :
                         p.strategy >= S_LAZY2 ? 2 : 3)
    return p, job, overlap
end

"""
    compress_job!(cc, p, level, data, job_start, job_end, overlap, last) -> Vector{UInt8}

Compress `data[job_start:job_end]` into blocks (no frame header), using up to
`overlap` preceding bytes as history. Jobs other than the first start with
invalidated repeat offsets and no previous entropy tables, so their output can
follow any preceding job in the same frame.
"""
function compress_job!(cc::CompressionContext, p::CParams, level::Integer, data::Vector{UInt8},
                       job_start::Int, job_end::Int, overlap::Int, last::Bool)
    reset_context!(cc, p, Int(level))
    if job_start > 1
        cc.rep = (0, 0, 0)          # unknown: never emit a repcode until real offsets are known
        cc.prep1 = cc.prep2 = 0
    end
    n = job_end - job_start + 1
    out = Vector{UInt8}(undef, n + (n >> 7) + 64 + 3 * (n ÷ BLOCK_SIZE_MAX + 1))
    pos = 1
    GC.@preserve data begin
        base = pointer(data)
        hist = max(1, job_start - overlap)
        hist < job_start && load_history!(cc, base, hist, job_start)
        off = job_start - 1
        bmax = block_size(p)
        while off < job_end
            bn = next_block_size(cc, base + off, job_end - off, bmax)
            lastb = last && off + bn == job_end
            length(out) < pos + bn + 16 && resize!(out, pos + bn + 1024)
            pos = compress_block!(cc, out, pos, base, base + off, base + off + bn, lastb)
            off += bn
        end
    end
    resize!(out, pos - 1)
    return out
end

"""Frame header bytes (as written by compress_frame!) for an input of n bytes."""
function frame_header_bytes(n::Int, p::CParams, checksum::Bool, frame::FrameOptions=DEFAULT_FRAME)
    out = Vector{UInt8}(undef, 32)
    pos = write_frame_header!(out, 1, n, p.window_log, checksum, UInt32(0), frame)
    return resize!(out, pos - 1)
end

# ---------------------------------------------------------------------------
# Streaming compression
# ---------------------------------------------------------------------------

"""
    StreamCompressor(; level=3, checksum=false, dict=nothing, pledged_size=nothing)

Incremental compressor producing one frame. Input is fed with
[`stream_write!`](@ref); compressed bytes accumulate in `sc.out[1:sc.olen]` and
are taken by the caller. Memory use is bounded by the window size of the level.

With `pledged_size` (or [`stream_pledge!`](@ref) before the first write), the
frame header records that content size and the compression parameters are
sized to it, as for one-shot compression. Exactly that many bytes must then be
written before the frame is finished.
"""
mutable struct StreamCompressor
    cc::CompressionContext
    level::Int
    checksum::Bool
    dict::Union{Nothing,ZstandardDictionary,PreparedDictionary}
    buf::Vector{UInt8}   # [history | pending input]
    len::Int             # valid bytes in buf
    pend::Int            # first byte not yet compressed (1-based)
    cap::Int             # maximum buffer size
    gran::Int            # compaction granularity (multiple of the chain table size)
    out::Vector{UInt8}
    olen::Int
    started::Bool
    finished::Bool
    xxh::ChecksumState
    pledged::Int         # pledged content size of the current frame, -1 if unknown
    total::Int           # bytes written to the current frame
    params::ParameterOverrides
    bsize::Int           # block size of the current frame
    frame::FrameOptions
    size_hint::Int       # expected input size when none is pledged (-1: none)
    consumed::Int        # input bytes of the current frame compressed so far
    long::Bool           # long-distance matching
    ldm::Union{Nothing,LdmState}
    nthreads::Int        # > 1: input is compressed in parallel jobs
    p::CParams           # parameters of the current frame
    job::Int             # job size and overlap (nthreads > 1)
    overlap::Int
    jobs::Vector{Task}   # jobs in flight, in output order
    pool::Vector{CompressionContext}
    pool_lock::ReentrantLock
    failed::Union{Nothing,Exception}   # a job failed: the frame cannot be completed
    deferred::Bool       # prepared dictionary, no pledge: tables chosen at the first block
end

function StreamCompressor(; level::Union{Nothing,Integer}=nothing, checksum::Bool=false,
                          dict::Union{Nothing,ZstandardDictionary,PreparedDictionary}=nothing,
                          pledged_size::Union{Nothing,Integer}=nothing,
                          params::ParameterOverrides=NO_OVERRIDES, frame::FrameOptions=DEFAULT_FRAME,
                          size_hint::Union{Nothing,Integer}=nothing, long::Bool=false,
                          nthreads::Integer=1)
    size_hint === nothing || size_hint >= 0 || throw(ArgumentError("size_hint must be non-negative"))
    nthreads >= 1 || throw(ArgumentError("nthreads must be at least 1"))
    if nthreads > 1 && (dict !== nothing || long)
        throw(ArgumentError("multithreaded streaming cannot be combined with dict, prefix or long"))
    end
    if dict isa PreparedDictionary
        use_prepared(dict, 0, level, params)    # checks level and parameters
        level = dict.level
        params = dict.overrides
    end
    level = level === nothing ? 3 : Int(level)
    sc = StreamCompressor(CompressionContext(), level, checksum, dict, UInt8[], 0, 1, 0, 0,
                          UInt8[], 0, false, false, ChecksumState(), -1, 0, params, BLOCK_SIZE_MAX,
                          frame, size_hint === nothing ? -1 : Int(size_hint), 0, long, nothing,
                          Int(nthreads), LEVEL_TABLE[4], 0, 0, Task[], CompressionContext[], ReentrantLock(),
                          nothing, false)
    pledged_size === nothing || stream_pledge!(sc, pledged_size)
    return sc
end

"""
    stream_pledge!(sc::StreamCompressor, n)

Pledge that the next frame will contain exactly `n` bytes (a negative `n`
means unknown). Must be called before the frame's first write.
"""
function stream_pledge!(sc::StreamCompressor, n::Integer)
    sc.started && throw(ArgumentError("the content size must be pledged before writing to the frame"))
    sc.pledged = n < 0 ? -1 : Int(n)
    return sc
end

function out_reserve!(sc::StreamCompressor, n::Int)
    need = sc.olen + n
    length(sc.out) < need && resize!(sc.out, max(need, 2 * length(sc.out)))
    return sc
end

function stream_begin!(sc::StreamCompressor)
    dict = sc.dict isa PreparedDictionary ? sc.dict.dict : sc.dict
    dlen = dict === nothing ? 0 : length(dict.content)
    if sc.dict isa PreparedDictionary && sc.pledged < 0
        # Without a pledge the input size is unknown until the stream finishes
        # or a block must be emitted: buffer the input until then, so that a
        # small stream can still use the prepared tables (libzstd uses its
        # CDict for streams of unknown size). Nothing is emitted before.
        # (Prepared dictionaries are not combined with nthreads > 1.)
        sc.cap = dlen + 3 * BLOCK_SIZE_MAX        # never reached: a block is emitted first
        sc.bsize = BLOCK_SIZE_MAX
        resize!(sc.buf, dlen + 2 * BLOCK_SIZE_MAX)
        copyto!(sc.buf, 1, dict.content, 1, dlen)
        sc.len = dlen
        sc.pend = sc.len + 1
        sc.deferred = true
    else
        pd = sc.dict isa PreparedDictionary && use_prepared(sc.dict, sc.pledged, nothing) ? sc.dict : nothing
        stream_setup!(sc, pd, true)
    end
    sc.xxh = ChecksumState()
    sc.total = 0
    sc.consumed = 0
    sc.started = true
    sc.finished = false
    return sc
end

# Choose the frame's parameters and tables (from the prepared dictionary `pd`
# if given) and write the frame header. With `fresh`, also put the dictionary
# content in the buffer; otherwise (a deferred start) it is already there,
# followed by the input buffered so far.
function stream_setup!(sc::StreamCompressor, pd::Union{Nothing,PreparedDictionary}, fresh::Bool)
    cc = sc.cc
    dict = sc.dict isa PreparedDictionary ? sc.dict.dict : sc.dict
    dlen = dict === nothing ? 0 : length(dict.content)
    if pd !== nothing
        p = pd.params
        # the input size is known here: pledged, or the whole stream (deferred start)
        use_prepared!(cc, pd, sc.pledged >= 0 ? sc.pledged : sc.total)
    else
        # parameters for the pledged size, else the size hint (ZSTD_c_srcSizeHint)
        expect = sc.pledged >= 0 ? sc.pledged : sc.size_hint
        p = compression_parameters(sc.level, expect < 0 ? -1 : expect + dlen, sc.params)
        if sc.long && sc.params.window_log < 0
            # long-distance matching uses a window of up to 128 MiB (as zstd --long)
            src_log = expect < 0 ? LDM_WINDOW_LOG : max(10, 64 - leading_zeros(UInt64(max(expect + dlen - 1, 1))))
            wlog = max(p.window_log, min(LDM_WINDOW_LOG, src_log))
            p = CParams(wlog, p.chain_log, p.hash_log, p.search_log, p.min_match, p.target_length, p.strategy)
        end
        reset_context!(cc, p, sc.level)
        dict === nothing || apply_dict_entropy!(cc, dict)
    end
    sc.p = p
    sc.ldm = sc.long ? LdmState(1 << p.window_log, ldm_min_match(p), ldm_hash_log(p), 1, dlen + 1) : nothing
    if sc.nthreads > 1
        sc.job, sc.overlap = mt_job_layout(p)
        empty!(sc.jobs)
    end
    window = 1 << p.window_log
    sc.bsize = block_size(p)
    sc.gran = 1 << max(p.chain_log, 17)
    sc.cap = window + dlen + sc.gran + 2 * BLOCK_SIZE_MAX
    # multithreaded: a whole job (four windows) plus its overlap must fit
    sc.nthreads > 1 && (sc.cap = max(sc.cap, window + sc.job + sc.gran + 2 * BLOCK_SIZE_MAX))
    if fresh
        resize!(sc.buf, min(sc.cap, max(dlen + 2 * BLOCK_SIZE_MAX, 1 << 18)))
        sc.len = 0
        if dlen > 0
            copyto!(sc.buf, 1, dict.content, 1, dlen)
            sc.len = dlen
        end
        sc.pend = sc.len + 1
    end
    dlen > 0 && pd === nothing && GC.@preserve sc load_dict!(cc, pointer(sc.buf), dlen)
    out_reserve!(sc, 32)
    sc.olen = write_frame_header!(sc.out, sc.olen + 1, sc.pledged, p.window_log, sc.checksum,
                                  dict === nothing ? UInt32(0) : dict.id, sc.frame) - 1
    cc.target_block = sc.frame.target_block_size
    sc.deferred = false
    return sc
end

# Shift tables and buffer down by `d` bytes (a multiple of sc.gran).
function rebase!(sc::StreamCompressor, d::Int)
    cc = sc.cc
    # an attached dictionary's tables cannot be shifted; inputs that attach
    # (attach_cutoff) are far smaller than the window, so this never happens
    cc.attached && error("internal error: rebasing a stream with an attached dictionary")
    dubt = cc.params.strategy == S_BTLAZY2
    for t in (is_lazy_family(cc.params) && !cc.hc ? (cc.htab,) : (cc.htab, cc.ctab))   # row tags are not positions
        marks = dubt && t === cc.ctab
        @inbounds for i in eachindex(t)
            if marks && iseven(i)
                # DUBT: keep the "unsorted" marks (second slot of each pair), and
                # never turn a shifted position into one
                t[i] == DUBT_UNSORTED && continue
                v = Int(t[i]) - d
                t[i] = v <= 1 ? Int32(0) : v % Int32
            else
                v = Int(t[i]) - d
                t[i] = v < 1 ? Int32(0) : v % Int32
            end
        end
    end
    h3 = cc.opt.h3
    @inbounds for i in eachindex(h3)
        v = Int(h3[i]) - d
        h3[i] = v < 1 ? Int32(0) : v % Int32
    end
    cc.opt.h3next = max(1, cc.opt.h3next - d)
    cc.next_to_update = max(1, cc.next_to_update - d)
    sc.ldm === nothing || ldm_rebase!(sc.ldm, d)
    copyto!(sc.buf, 1, sc.buf, d + 1, sc.len - d)
    sc.len -= d
    sc.pend -= d
    return sc
end

# Make room for n more input bytes (n <= BLOCK_SIZE_MAX).
# Grow a buffer to exactly `n` bytes, keeping its first `keep` bytes (resize!
# over-allocates, which would make stream memory up to twice the window).
function grow_exact(v::Vector{UInt8}, n::Int, keep::Int)
    w = Vector{UInt8}(undef, n)
    copyto!(w, 1, v, 1, keep)
    return w
end

function make_input_room!(sc::StreamCompressor, n::Int)
    sc.len + n <= length(sc.buf) && return sc
    if length(sc.buf) < sc.cap
        sc.buf = grow_exact(sc.buf, min(sc.cap, max(2 * length(sc.buf), sc.len + n)), sc.len)
        sc.len + n <= length(sc.buf) && return sc
    end
    window = 1 << sc.cc.params.window_log
    d = ((sc.pend - 1 - window) ÷ sc.gran) * sc.gran
    if d > 0
        rebase!(sc, d)
    end
    sc.len + n > length(sc.buf) && resize!(sc.buf, sc.len + n)
    return sc
end

function stream_block_size(sc::StreamCompressor, pending::Int)
    # deferred start: a block is about to be emitted, the size is still unknown
    sc.deferred && stream_setup!(sc, nothing, false)
    GC.@preserve sc begin
        return next_block_size(sc.cc, pointer(sc.buf, sc.pend), pending, sc.bsize)
    end
end

function emit_block!(sc::StreamCompressor, bn::Int, last::Bool)
    # deferred start: more than a block of input (or a flush), size still unknown
    sc.deferred && stream_setup!(sc, nothing, false)
    out_reserve!(sc, bn + 64)
    GC.@preserve sc begin
        base = pointer(sc.buf)
        ldm = nothing
        if sc.ldm !== nothing
            ldm_scan!(sc.ldm, base, sc.len)        # long matches over everything buffered
            ldm = sc.ldm.cur
        end
        sc.olen = compress_block!(sc.cc, sc.out, sc.olen + 1, base, base + sc.pend - 1,
                                  base + sc.pend - 1 + bn, last, ldm) - 1
    end
    sc.pend += bn
    sc.consumed += bn
    return sc
end

# ---- multithreaded streaming: jobs as in one-shot multithreaded compression

function append_out!(sc::StreamCompressor, part::Vector{UInt8})
    out_reserve!(sc, length(part))
    copyto!(sc.out, sc.olen + 1, part, 1, length(part))
    sc.olen += length(part)
    return sc
end

# Move finished jobs' output to sc.out, in order; wait for the oldest while
# more than `keep` are in flight.
function collect_jobs!(sc::StreamCompressor, keep::Int)
    while !isempty(sc.jobs) && (length(sc.jobs) > keep || istaskdone(sc.jobs[1]))
        part = try
            fetch(sc.jobs[1])
        catch e
            # The job's blocks are lost, so no later call may finish the frame.
            sc.failed = e
            rethrow()
        end
        popfirst!(sc.jobs)
        append_out!(sc, part)
    end
    return sc
end

function check_failed(sc::StreamCompressor)
    sc.failed === nothing ||
        throw(ArgumentError("a compression job of this frame failed earlier ($(sc.failed)); " *
                            "the frame cannot be completed"))
    return nothing
end

# Compress the next `n` pending bytes as a job on another task.
function dispatch_job!(sc::StreamCompressor, n::Int, last::Bool)
    # Copy a whole window of history, as one-shot jobs see the whole input:
    # only `overlap` bytes of it are indexed, but matches found there may
    # extend backwards into the rest (offsets never exceed the window).
    hist = min(1 << sc.p.window_log, sc.pend - 1)
    jd = sc.buf[sc.pend - hist:sc.pend + n - 1]          # own copy: the buffer moves on
    p = sc.p; level = sc.level; overlap = sc.overlap
    collect_jobs!(sc, sc.nthreads - 1)
    t = Threads.@spawn begin
        cc = lock(() -> isempty(sc.pool) ? CompressionContext() : pop!(sc.pool), sc.pool_lock)
        try
            compress_job!(cc, p, level, jd, hist + 1, length(jd), overlap, last)
        finally
            lock(() -> push!(sc.pool, cc), sc.pool_lock)
        end
    end
    push!(sc.jobs, t)
    sc.pend += n
    sc.consumed += n
    collect_jobs!(sc, sc.nthreads)
    return sc
end

"""
    stream_write!(sc, data::AbstractVector{UInt8})

Feed input. Full blocks are compressed as soon as more input follows them.
"""
function stream_write!(sc::StreamCompressor, data::AbstractVector{UInt8})
    sc.finished && error("stream already finished")
    check_failed(sc)
    sc.started || stream_begin!(sc)
    if sc.pledged >= 0 && sc.total + length(data) > sc.pledged
        throw(ArgumentError("writing $(length(data)) more bytes exceeds the pledged content size " *
                            "of $(sc.pledged) bytes ($(sc.total) written)"))
    end
    sc.total += length(data)
    i = firstindex(data)
    stop = lastindex(data)
    while i <= stop
        k = min(stop - i + 1, BLOCK_SIZE_MAX)
        make_input_room!(sc, k)
        copyto!(sc.buf, sc.len + 1, data, i, k)
        sc.len += k
        i += k
        # keep the last (possibly full) block or job pending so it can be marked last
        if sc.nthreads > 1
            while sc.len - sc.pend + 1 > sc.job
                dispatch_job!(sc, sc.job, false)
            end
        else
            while sc.len - sc.pend + 1 > sc.bsize
                emit_block!(sc, stream_block_size(sc, sc.len - sc.pend + 1), false)
            end
        end
    end
    sc.checksum && checksum_update!(sc.xxh, data)
    return sc
end

"""Compress all pending input into a non-final block, so that it can be decoded."""
function stream_flush!(sc::StreamCompressor)
    sc.started || stream_begin!(sc)
    sc.finished && return sc
    check_failed(sc)
    if sc.nthreads > 1
        n = sc.len - sc.pend + 1
        n > 0 && dispatch_job!(sc, n, false)
        collect_jobs!(sc, 0)
        return sc
    end
    while (n = sc.len - sc.pend + 1) > 0
        emit_block!(sc, stream_block_size(sc, n), false)
    end
    return sc
end

"""Finish the frame: compress remaining input as the last block and append the checksum."""
function stream_finish!(sc::StreamCompressor)
    sc.finished && return sc
    check_failed(sc)
    sc.started || stream_begin!(sc)
    if sc.pledged >= 0 && sc.total != sc.pledged
        throw(ArgumentError("frame finished after $(sc.total) bytes, but $(sc.pledged) were pledged"))
    end
    # deferred start: the whole input is known now
    sc.deferred && stream_setup!(sc, use_prepared(sc.dict, sc.total, nothing) ? sc.dict : nothing, false)
    n = sc.len - sc.pend + 1
    if sc.nthreads > 1
        n > 0 && dispatch_job!(sc, n, true)
        collect_jobs!(sc, 0)
    end
    if sc.nthreads > 1 && n > 0
        # the last job ended the frame
    elseif n > 0
        while n > 0
            bn = stream_block_size(sc, n)
            emit_block!(sc, bn, bn == n)
            n -= bn
        end
    else
        out_reserve!(sc, 3)
        sc.olen = write_block_header!(sc.out, sc.olen + 1, true, 0, 0) - 1
    end
    if sc.checksum
        out_reserve!(sc, 4)
        h = checksum_digest(sc.xxh)
        for k in 0:3
            sc.out[sc.olen + 1 + k] = (h >> (8k)) % UInt8
        end
        sc.olen += 4
    end
    sc.finished = true
    sc.started = false
    sc.pledged = -1          # a pledge applies to one frame
    return sc
end

include("dictbuilder.jl")

end # module
