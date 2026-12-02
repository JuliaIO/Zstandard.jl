using Zstandard
using Zstandard: prepare_dictionary, ZstandardDictionary
using Test
using Zstd_jll

# Encoder tuning: the choices that depart from libzstd, and libzstd's own
const ET = Zstandard.Encoder

function libzstd_decode_tuning(frame::Vector{UInt8}, dictbytes::Vector{UInt8})
    dctx = ccall((:ZSTD_createDCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    out = Vector{UInt8}(undef, 1 << 24)
    n = ccall((:ZSTD_decompress_usingDict, Zstd_jll.libzstd), Csize_t,
              (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t),
              dctx, out, length(out), frame, length(frame), dictbytes, length(dictbytes))
    ccall((:ZSTD_freeDCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), dctx)
    @assert ccall((:ZSTD_isError, Zstd_jll.libzstd), Cuint, (Csize_t,), n) == 0
    return resize!(out, n)
end

# chunks of a shared library: binary records where far 4-byte matches abound
function tuning_bin_records(n, seed)
    lib = read(Zstd_jll.libzstd_path)
    x = UInt64(seed)
    map(1:n) do _
        x = x * 6364136223846793005 + 1442695040888963407
        o = Int((x >> 33) % (length(lib) - 1000)) + 1
        lib[o:o + 300 + Int((x >> 20) % 500)]
    end
end

with_tuning(f, t) = (old = ET.set_tuning!(t); try f() finally ET.set_tuning!(old) end)

@testset "Encoder tuning" begin
    @test ET.tuning() === ET.TUNING_DEFAULT
    @test ET.Tuning() == ET.TUNING_DEFAULT
    # set_tuning! returns the previous setting and checks its argument
    @test with_tuning(() -> ET.tuning(), ET.TUNING_LIBZSTD) === ET.TUNING_LIBZSTD
    @test ET.tuning() === ET.TUNING_DEFAULT
    for bad in (ET.Tuning(dms_far_min4=3), ET.Tuning(attach_own_log_extra=-1), ET.Tuning(train_steps=0),
                ET.Tuning(train_d=7), ET.Tuning(prepared_fast_hash_log_max=31))
        @test_throws ArgumentError ET.set_tuning!(bad)
    end
    @test ET.tuning() === ET.TUNING_DEFAULT

    lib = Zstd_jll.libzstd
    big = vcat(read(Zstd_jll.libzstd_path), Vector{UInt8}(repeat("tuning: the quick brown fox jumps over the lazy dog\n", 20_000)))
    # window_per_position: libzstd's fast parsers bound matches per block; the
    # default reaches a full window back from each position (only inputs larger
    # than the window differ)
    for level in (1, 3)
        a = compress(big; level, window_log=17)
        b = with_tuning(() -> compress(big; level, window_log=17), ET.TUNING_LIBZSTD)
        c = with_tuning(() -> compress(big; level, window_log=17), ET.Tuning(window_per_position=false))
        @test decompress(a) == big && decompress(b) == big && libzstd_decode_tuning(b, UInt8[]) == big
        @test length(a) < length(c)
        @test compress(big[1:100_000]; level) == with_tuning(() -> compress(big[1:100_000]; level), ET.Tuning(window_per_position=false))
    end

    train = tuning_bin_records(400, 1)
    dbytes = train_dictionary(train; dict_size=8192)
    dict = parse_dictionary(dbytes)
    recs = tuning_bin_records(100, 2)
    dlen = length(dict.content)
    # (levels 2 and 3 with this dictionary: fast and dfast with 4-byte matches,
    # the only ones dms_far_min4 can skip)
    for level in (2, 3)
        @test prepare_dictionary(dict; level).params.min_match == 4
        # prepared_fast_hash_log_max: libzstd's CDict row, or sized for the dictionary
        row = ET.compression_parameters(level, dlen + ET.CDICT_SRC_ADDED)
        pd = prepare_dictionary(dict; level)
        pl = with_tuning(() -> prepare_dictionary(dict; level), ET.Tuning(prepared_fast_hash_log_max=0))
        @test pl.params.hash_log == row.hash_log < pd.params.hash_log
        # attach_own_log_extra: the input's own tables, one size up or the input's row
        cc = ET.CompressionContext()
        ET.use_prepared!(cc, pd, 600)
        n1 = length(cc.htab)
        with_tuning(() -> ET.use_prepared!(cc, pd, 600), ET.Tuning(attach_own_log_extra=0))
        @test length(cc.htab) * 2 == n1
        # dms_far_min4: far 4-byte dictionary matches are taken without the limit
        fa = [compress(r; dict=pd) for r in recs]
        fb = with_tuning(() -> [compress(r; dict=pd) for r in recs], ET.Tuning(dms_far_min4=typemax(Int)))
        @test fa != fb
        for frames in (fa, fb), i in 1:20
            @test decompress(frames[i]; dict) == recs[i]
            @test libzstd_decode_tuning(frames[i], dbytes) == recs[i]
        end
    end
    # prepared_rows_within_window: row tables capped at 2^window_log entries
    d16 = ZstandardDictionary(reduce(vcat, train)[1:16384])
    for level in (5, 9)
        a = prepare_dictionary(d16; level).params
        b = with_tuning(() -> prepare_dictionary(d16; level).params, ET.TUNING_LIBZSTD)
        @test a.hash_log <= a.window_log < b.hash_log
    end
    # every setting round-trips, through libzstd too
    for level in (-1, 1, 3, 4, 6, 9, 13, 19)
        pdl = with_tuning(() -> prepare_dictionary(dict; level), ET.TUNING_LIBZSTD)
        for r in recs[1:10]
            f = with_tuning(() -> compress(r; dict=pdl), ET.TUNING_LIBZSTD)
            @test decompress(f; dict) == r && libzstd_decode_tuning(f, dbytes) == r
        end
    end
    # train_steps, train_d: the default search of train_dictionary
    jrecs = [Vector{UInt8}("{\"id\":$i,\"name\":\"user$(i % 31)\",\"ok\":$(isodd(i))}") for i in 1:300]
    with_tuning(ET.TUNING_LIBZSTD) do
        @test train_dictionary(jrecs; dict_size=2048) == train_dictionary(jrecs; dict_size=2048, d=8, steps=4)
    end
    @test train_dictionary(jrecs; dict_size=2048) == train_dictionary(jrecs; dict_size=2048, d=nothing, steps=8)
    @test ET.tuning() === ET.TUNING_DEFAULT
end

@testset "Two dictionary candidates at the fast strategy" begin
    # a prepared fast dictionary keeps each hash's newest position and, as
    # libzstd's CDict, every third position (the others only into empty
    # slots); attached inputs take the longer match of the two
    recs = [Vector{UInt8}("{\"id\":$i,\"user\":\"user$(i % 97)\",\"email\":\"u$i@example.com\",\"note\":\"record $i\"}")
            for i in 1:3000]
    dbytes = train_dictionary(recs[1:2000]; dict_size=32 * 1024)
    dict = parse_dictionary(dbytes)
    test = recs[2001:2300]
    c = dict.content
    for level in (-1, 1, 2)
        pd = prepare_dictionary(dict; level)
        p = pd.params
        @test p.strategy == ET.S_FAST
        # the second table is libzstd's fill
        ref = zeros(Int32, length(pd.htab))
        GC.@preserve c ET.fill_sampled!(ref, p.hash_log, clamp(p.min_match, 4, 7), pointer(c), length(c) - 8)
        @test pd.htab2 == ref && pd.htab != ref
        both = [compress(r; dict=pd) for r in test]
        for i in 1:20
            @test decompress(both[i]; dict) == test[i]
            @test libzstd_decode_tuning(both[i], dbytes) == test[i]
        end
        # with libzstd's tuning, that one table only
        pl = with_tuning(() -> prepare_dictionary(dict; level), ET.Tuning(dms_fast_two_candidates=false))
        @test isempty(pl.htab2) && pl.htab == ref
        one = with_tuning(() -> [compress(r; dict=pl) for r in test], ET.Tuning(dms_fast_two_candidates=false))
        @test all(i -> decompress(one[i]; dict) == test[i], 1:20)
        # the longer of two candidates: no larger in total than either alone
        newest = with_tuning(ET.Tuning(dms_fast_two_candidates=false)) do
            pn = prepare_dictionary(dict; level)
            copyto!(pn.htab, pd.htab)                    # the newest positions only
            [compress(r; dict=pn) for r in test]
        end
        @test sum(length, both) <= min(sum(length, one), sum(length, newest))
    end
    # other strategies keep one table
    @test isempty(prepare_dictionary(dict; level=3).htab2)
end
