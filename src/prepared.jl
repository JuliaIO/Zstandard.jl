# Prepared (digested) dictionaries, after libzstd's ZSTD_CDict. Included in
# module Encoder.
#
# Compressing with a plain ZstandardDictionary hashes the whole dictionary content
# into the match-finder tables and rebuilds its entropy tables on every call,
# which dominates the cost for small inputs. A PreparedDictionary does that
# once for a given level; each compression then only copies the tables.

"""Input size a prepared dictionary's tables are sized for (dictionary plus
this many bytes), like libzstd's CDicts, which are sized for small inputs.
Inputs for which dictionary + input exceed the prepared window get parameters
sized to the input and load the dictionary content afresh instead."""
const PREPARED_DICT_SRC_HINT = 16 << 10

# libzstd's ZSTD_getCParamRowSize for a CDict (unknown source size): the
# parameter row is chosen for dictionary content + this many bytes.
const CDICT_SRC_ADDED = 500

"""
    PreparedDictionary

A dictionary digested for compression at one level: match-finder tables with
the dictionary content inserted, and its entropy tables, ready to be copied
into a compression context. Create with [`prepare_dictionary`](@ref).
Read-only after creation, so it can be shared between tasks. Use
[`compression_level`](@ref) and `ZstandardDictionary(pd)` to inspect it; its
fields are internal.
"""
struct PreparedDictionary
    dict::ZstandardDictionary
    level::Int
    overrides::ParameterOverrides
    params::CParams
    htab::Vector{Int32}
    htab2::Vector{Int32}          # fast: a second hash table (Tuning.dms_fast_two_candidates)
    ctab::Vector{Int32}
    next_to_update::Int
    hc::Bool                      # greedy to lazy2: hash chains rather than rows
    ll::FSECTable; ml::FSECTable; of::FSECTable
    huf::HufCTable
    has_entropy::Bool
end

"""
    compression_level(pd::PreparedDictionary) -> Int

The level `pd` was prepared for, which every compression with it uses.
"""
compression_level(pd::PreparedDictionary) = pd.level

"""
    ZstandardDictionary(pd::PreparedDictionary) -> ZstandardDictionary

The dictionary `pd` was prepared from: the one to decompress its frames with.
"""
ZstandardDictionary(pd::PreparedDictionary) = pd.dict

Base.show(io::IO, pd::PreparedDictionary) =
    print(io, "PreparedDictionary(id=", pd.dict.id, ", ", length(pd.dict.content),
          " bytes of content, level ", pd.level, ")")

"""
    prepare_dictionary(dict::ZstandardDictionary; level=3, params...) -> PreparedDictionary

Digest `dict` for compression at `level`. Pass the result as `dict` to
`compress`, `ZstandardCompressorStream` or `ZstandardCompressor`; it compresses
small inputs much faster than the plain dictionary (the output is still
decoded with the plain `ZstandardDictionary`). The level is fixed: compressing with
a different `level` throws an `ArgumentError`. Explicit compression parameters
(`window_log`, `hash_log`, ...; see [`compress`](@ref Zstandard.compress)) are fixed
at preparation as well.
"""
function prepare_dictionary(dict::ZstandardDictionary; level::Integer=3, kwargs...)
    level = normalize_level(level)
    ov = parameter_overrides(; kwargs...)
    dlen = length(dict.content)
    # As libzstd's CDict (ZSTD_createCDict: ZSTD_getCParams with an unknown
    # source size and the dictionary, i.e. the parameter row for dictionary +
    # ~500 bytes), whose strategy and search parameters compression uses for
    # small inputs: with a small dictionary that is the <= 16 KiB row (level 5
    # is lazy there, not greedy). The window stays sized for dictionary +
    # PREPARED_DICT_SRC_HINT, which decides the inputs that use these tables.
    prow = compression_parameters(level, dlen + CDICT_SRC_ADDED, ov)
    pwin = compression_parameters(level, dlen + PREPARED_DICT_SRC_HINT, ov)
    p = CParams(max(pwin.window_log, prow.window_log), prow.chain_log, prow.hash_log,
                prow.search_log, prow.min_match, prow.target_length, prow.strategy)
    t = tuning()
    if p.strategy <= S_DFAST && ov.hash_log < 0 && t.prepared_fast_hash_log_max > 0
        # Small inputs search these tables in place (attach_cutoff), so their
        # size costs nothing per call: size the (long) hash table for the
        # dictionary rather than the level's small-input row, which collides
        # far more often (Tuning.prepared_fast_hash_log_max).
        p = CParams(p.window_log, p.chain_log,
                    max(p.hash_log, min(p.window_log + 1, t.prepared_fast_hash_log_max)),
                    p.search_log, p.min_match, p.target_length, p.strategy)
    elseif S_GREEDY <= p.strategy <= S_LAZY2 && t.prepared_rows_within_window
        # The tables are copied on every use, so keep them tight: a chain of
        # 2^window_log entries already covers every dictionary + input position.
        p = CParams(p.window_log,
                    ov.chain_log >= 0 ? p.chain_log : min(p.chain_log, p.window_log),
                    ov.hash_log >= 0 ? p.hash_log : min(p.hash_log, p.window_log),
                    p.search_log, p.min_match, p.target_length, p.strategy)
    end
    # libzstd's CDict searches hash chains rather than rows when its own window
    # log is at most 14 (dictionaries under ~16 KB), and so do the inputs using
    # it: every position stays reachable, where a row keeps only the latest few
    # of a common prefix (records start alike) and loses the longer matches
    # further back (4% larger output on small JSON records with a 4 KB
    # dictionary at levels 4 and 6).
    hc = uses_hc(CParams(prow.window_log, p.chain_log, p.hash_log, p.search_log, p.min_match,
                         p.target_length, p.strategy))
    cc = CompressionContext()
    htab2 = Int32[]
    reset_context!(cc, p, level; hc)
    apply_dict_entropy!(cc, dict)
    src = dict.content
    GC.@preserve src begin
        base = pointer(src)
        load_dict!(cc, base, dlen)           # fast / dfast tables (each hash's newest position)
        if p.strategy == S_FAST
            # libzstd's CDict table (ZSTD_fillHashTableForCDict): every third
            # position, the others only into empty slots; with
            # dms_fast_two_candidates in addition to the newest positions
            sampled = zeros(Int32, length(cc.htab))
            fill_sampled!(sampled, p.hash_log, clamp(p.min_match, 4, 7), base, dlen - HASH_READ_SIZE)
            if t.dms_fast_two_candidates
                htab2 = sampled
            else
                copyto!(cc.htab, sampled)
            end
        end
        # Hash-chain and binary-tree strategies insert positions lazily; do it
        # now for every position whose 8-byte read stays inside the content.
        last = dlen - HASH_READ_SIZE
        if last >= 1 && hc
            mls = clamp(p.min_match, 4, 6)
            GC.@preserve cc hc_insert!(pointer(cc.htab), pointer(cc.ctab), p.hash_log, p.chain_log, mls,
                                       base, 1, last + 1)
            cc.next_to_update = last + 1
        elseif last >= 1 && S_GREEDY <= p.strategy <= S_LAZY2
            mls = clamp(p.min_match, 4, 6)
            GC.@preserve cc begin
                rl = row_log(p)
                row_insert!(pointer(cc.htab), Ptr{UInt8}(pointer(cc.ctab)), p.hash_log - rl, rl, mls,
                            base, 1, last + 1)
            end
            cc.next_to_update = last + 1
        elseif last >= 1 && p.strategy >= S_BTLAZY2
            mls = p.strategy == S_BTLAZY2 ? clamp(p.min_match, 4, 6) : clamp(p.min_match, 3, 4)
            next = 1
            GC.@preserve cc begin
                while next <= last
                    next += bt_insert1!(pointer(cc.htab), pointer(cc.ctab), p.hash_log, p.chain_log - 1,
                                        mls, 1 << p.search_log, base, ptr_of(next, base), base + dlen, 1)
                end
            end
            cc.next_to_update = min(next, last + 1)
        end
    end
    tables = (FSECTable(), FSECTable(), FSECTable())
    copy_ctable!(tables[1], cc.ll_prev); copy_ctable!(tables[2], cc.ml_prev); copy_ctable!(tables[3], cc.of_prev)
    huf = HufCTable(cc.huf_prev.maxsym, cc.huf_prev.tl, copy(cc.huf_prev.nbits), copy(cc.huf_prev.code),
                    zeros(Int, 16), zeros(Int, 16))
    return PreparedDictionary(dict, level, ov, p, copy(cc.htab), htab2, copy(cc.ctab), cc.next_to_update, hc,
                              tables..., huf, cc.huf_prev_ok)
end

"""Fill a fast hash table as libzstd's ZSTD_fillHashTableForCDict: positions
1, 4, 7, ... (up to `last`) overwrite, the two after each only fill empty slots."""
function fill_sampled!(tab::Vector{Int32}, hlog::Int, mls::Int, base::Ptr{UInt8}, last::Int)
    i = 1
    @inbounds while i + 2 <= last
        for q in 0:2
            h = zhash(ptr_of(i + q, base), hlog, mls) + 1
            (q == 0 || tab[h] == 0) && (tab[h] = (i + q) % Int32)
        end
        i += 3
    end
    return tab
end

"""Largest input for which a prepared dictionary's tables are searched in place
(attached) rather than copied into the context, per strategy (libzstd's
attachDictSizeCutoffs)."""
attach_cutoff(p::CParams) = p.strategy <= S_DFAST ? 8 << 10 :
                            p.strategy == S_GREEDY ? 16 << 10 :
                            p.strategy <= S_BTLAZY2 ? 32 << 10 : 256 << 10

"""
Set up `cc` from a prepared dictionary (instead of reset_context! + loading the
content), for an input of `n` bytes (-1: unknown). Small inputs attach the
dictionary: its tables are searched in place and the context's own tables are
sized for the input, so nothing proportional to the dictionary's tables is
copied or cleared. Otherwise the tables are copied.
"""
function use_prepared!(cc::CompressionContext, pd::PreparedDictionary, n::Integer=-1)
    p = pd.params
    if 0 <= n <= attach_cutoff(p)
        # own tables sized for the input (never larger than the dictionary's);
        # everything else, the window included, as prepared
        # (Tuning.attach_own_log_extra sizes up from the input's row)
        q = compression_parameters(pd.level, n, pd.overrides)
        k = tuning().attach_own_log_extra
        q = CParams(q.window_log, q.chain_log + k, q.hash_log + k, q.search_log, q.min_match, q.target_length, q.strategy)
        own = CParams(p.window_log, min(p.chain_log, q.chain_log), min(p.hash_log, q.hash_log),
                      p.search_log, p.min_match, p.target_length, p.strategy)
        # (the optimal parser's 3-byte table indexes the input only: size it so)
        reset_context!(cc, own, pd.level; h3log=min(HASHLOG3_MAX, q.window_log), hc=pd.hc)
        cc.attached = true
        cc.dhtab = pd.htab; cc.dhlog = p.hash_log
        cc.dhtab2 = pd.htab2
        cc.dctab = pd.ctab
        bt = p.strategy >= S_BTLAZY2           # binary tree (btlazy2 and the optimal parser)
        cc.dclog = pd.hc ? p.chain_log : is_lazy_family(p) ? row_log(p) : bt ? p.chain_log - 1 : p.chain_log
        # tree slots hold the last 2^dclog inserted positions; chains end at
        # the last inserted position
        cc.dlow = bt ? max(0, pd.next_to_update - 1 - (1 << cc.dclog)) : pd.hc ? pd.next_to_update - 1 : 0
        # the own tables index the input only (rows insert lazily from here)
        cc.next_to_update = length(pd.dict.content) + 1
    else
        reset_context!(cc, p, pd.level; clear=false, hc=pd.hc)
        copyto!(cc.htab, pd.htab)
        if !isempty(pd.ctab)
            length(cc.ctab) != length(pd.ctab) && resize!(cc.ctab, length(pd.ctab))
            copyto!(cc.ctab, pd.ctab)
        end
        cc.next_to_update = pd.next_to_update
    end
    d = pd.dict
    cc.rep = d.rep_offsets
    cc.prep1, cc.prep2 = d.rep_offsets[1], d.rep_offsets[2]
    if pd.has_entropy
        copy_ctable!(cc.ll_prev, pd.ll); copy_ctable!(cc.ml_prev, pd.ml); copy_ctable!(cc.of_prev, pd.of)
        cc.ll_prev_ok = cc.ml_prev_ok = cc.of_prev_ok = true
        h = cc.huf_prev
        h.maxsym = pd.huf.maxsym; h.tl = pd.huf.tl
        copyto!(h.nbits, pd.huf.nbits); copyto!(h.code, pd.huf.code)
        cc.huf_prev_ok = true
        cc.huf_prev_valid = h.maxsym == 255 && all(>(0), view(h.nbits, 1:256))
    end
    return cc
end

"""Whether `pd`'s tables should be used for an input of `n` bytes at `level`
(dictionary + input fit the prepared window); otherwise its dictionary is loaded normally."""
function use_prepared(pd::PreparedDictionary, n::Integer, level, ov::ParameterOverrides=NO_OVERRIDES)
    level === nothing || normalize_level(level) == pd.level ||
        throw(ArgumentError("dictionary was prepared for level $(pd.level), not level $level"))
    ov === NO_OVERRIDES || ov == pd.overrides ||
        throw(ArgumentError("compression parameters are fixed by the prepared dictionary"))
    return 0 <= n && n + length(pd.dict.content) <= 1 << pd.params.window_log
end
