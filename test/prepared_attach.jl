using Zstandard
using Zstandard: prepare_dictionary, ZstandardCompressionContext, compress!
using Test
using Zstd_jll

# Prepared dictionaries searched in place ("attached") for small inputs, instead
# of copying their tables into the context: fast and dfast up to 8 KiB, greedy
# 16 KiB, lazy, lazy2 and btlazy2 32 KiB, the optimal parser 256 KiB.

jrec(i) = Vector{UInt8}("{\"id\":$(i),\"user\":\"user$(i % 97)\",\"email\":\"u$(i)@example.com\"," *
    "\"active\":$(isodd(i)),\"score\":$(i * 37 % 1000),\"tags\":[\"t$(i % 7)\",\"t$(i % 11)\"]," *
    "\"note\":\"record number $(i) of the sample set\"}")

# libzstd decoding with a dictionary
function libzstd_decode(frame::Vector{UInt8}, dictbytes::Vector{UInt8})
    dctx = ccall((:ZSTD_createDCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    out = Vector{UInt8}(undef, 1 << 20)
    n = ccall((:ZSTD_decompress_usingDict, Zstd_jll.libzstd), Csize_t,
              (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t),
              dctx, out, length(out), frame, length(frame), dictbytes, length(dictbytes))
    ccall((:ZSTD_freeDCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), dctx)
    @assert ccall((:ZSTD_isError, Zstd_jll.libzstd), Cuint, (Csize_t,), n) == 0
    return resize!(out, n)
end

@testset "Attached prepared dictionaries" begin
    train = [jrec(i) for i in 1:600]
    dbytes = train_dictionary(train; dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    big = reduce(vcat, [jrec(i) for i in 900:1200])            # ~45 KB
    inputs = [jrec(5000), UInt8[], UInt8[0x41], big[1:4000], big[1:8192], big[1:8193],
              big[1:16384], big[1:16385], big[1:32768], big[1:32769], big]
    for level in (-5, -1, 1, 2, 3, 4, 5, 6, 9, 11, 12, 13, 16, 19, 22)
        pd = prepare_dictionary(dict; level)
        ctx = ZstandardCompressionContext(; level, dict=pd)
        out = UInt8[]
        for d in inputs
            c = compress(d; dict=pd)
            @test decompress(c; dict) == d
            @test libzstd_decode(c, dbytes) == d
            # a reused context gives the same frame (attached or not)
            @test compress!(ctx, out, d) == c
        end
        # the dictionary helps: records compress far better than without it
        @test length(compress(jrec(5000); dict=pd)) < length(compress(jrec(5000); level)) ÷ 2
    end

    # one context alternating dictionaries, levels and sizes (its input buffer
    # keeps the last dictionary's content in place)
    dict2 = parse_dictionary(train_dictionary([jrec(i) for i in 2001:2600]; dict_size=4 * 1024))
    pds = [prepare_dictionary(dict; level=1), prepare_dictionary(dict2; level=3), prepare_dictionary(dict; level=6),
           prepare_dictionary(dict2; level=12), prepare_dictionary(dict; level=19)]
    cc = Zstandard.Encoder.CompressionContext()
    for k in 1:30
        pd = pds[mod1(k, 5)]
        d = isodd(k) ? jrec(7000 + k) : big[1:min(length(big), 1500k)]
        c = Zstandard.Encoder.compress_frame!(cc, d, pd.level; dict=pd)
        # attached only for small inputs (that fit the prepared window)
        @test cc.attached == (length(d) <= Zstandard.Encoder.attach_cutoff(pd.params) &&
                              Zstandard.Encoder.use_prepared(pd, length(d), nothing))
        @test decompress(c; dict=Zstandard.ZstandardDictionary(pd)) == d
        # and plain compression in between
        @test decompress(Zstandard.Encoder.compress_frame!(cc, d, 3)) == d
        @test !cc.attached
    end

    # streams: pledged, and unpledged (decided when the stream finishes)
    for level in (3, 6, 12, 19), d in (jrec(9000), big[1:8000], big[1:30000], big), pledged in (nothing, length(d))
        pd = prepare_dictionary(dict; level)
        io = IOBuffer()
        s = ZstandardCompressorStream(io; dict=pd, pledged_size=pledged, close_io=false)
        write(s, d); close(s)
        c = take!(io)
        @test decompress(c; dict) == d
        @test libzstd_decode(c, dbytes) == d
    end
end

@testset "Optimal parser statistics from the dictionary" begin
    # the first block's prices start from the dictionary's entropy tables, as
    # libzstd's ZSTD_rescaleFreqs: literal frequency 2^(11 - code length)
    train = [jrec(i) for i in 1:600]
    dbytes = train_dictionary(train; dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    pd = prepare_dictionary(dict; level=19)
    cc = Zstandard.Encoder.CompressionContext()
    Zstandard.Encoder.use_prepared!(cc, pd, 300)
    @test cc.huf_prev_ok
    Zstandard.Encoder.seed_stats_dict!(cc)
    h = cc.huf_prev
    for lit in (0x22, 0x61, 0x7a)          # '"', 'a', 'z'
        b = Int(h.nbits[lit + 1])
        @test cc.opt.litf[lit + 1] == (b > 0 ? 1 << (11 - b) : 1)
    end
    # end to end: small records compress at least as well as with libzstd
    recs = [jrec(i) for i in 3001:3200]
    cctx = ccall((:ZSTD_createCCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    dst = Vector{UInt8}(undef, 4096)
    for level in (16, 19)
        pd = prepare_dictionary(dict; level)
        jl = sum(r -> length(compress(r; dict=pd)), recs)
        c = sum(recs) do r
            Int(ccall((:ZSTD_compress_usingDict, Zstd_jll.libzstd), Csize_t,
                      (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Cint),
                      cctx, dst, length(dst), r, length(r), dbytes, length(dbytes), level))
        end
        @test jl <= 1.01 * c
    end
    ccall((:ZSTD_freeCCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), cctx)
end

@testset "Small literal runs reuse the dictionary's Huffman table" begin
    # As libzstd's HUF_flags_preferRepeat (strategies below lazy, up to 1 KiB of
    # literals): the dictionary's table codes even ~10 literals, where a
    # flatness heuristic would otherwise store them raw.
    train = [jrec(i) for i in 1:600]
    dbytes = train_dictionary(train; dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    recs = [jrec(i) for i in 3001:3200]
    cctx = ccall((:ZSTD_createCCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    dst = Vector{UInt8}(undef, 4096)
    for level in (1, 3)
        pd = prepare_dictionary(dict; level)
        frames = [compress(r; dict=pd) for r in recs]
        @test all(f -> decompress(f; dict) == recs[findfirst(==(f), frames)], frames[1:20])
        # literal section type 3 (treeless) in the single compressed block
        treeless = count(frames) do f
            p = Zstandard.frame_header(f).header_size + 1
            ((f[p] >> 1) & 3) == 2 && (f[p + 3] & 3) == 3
        end
        @test treeless > length(recs) ÷ 3       # (libzstd: 166 and 95 of 200)
        c = sum(recs) do r
            Int(ccall((:ZSTD_compress_usingDict, Zstd_jll.libzstd), Csize_t,
                      (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Cint),
                      cctx, dst, length(dst), r, length(r), dbytes, length(dbytes), level))
        end
        @test sum(length, frames) <= c
    end
    ccall((:ZSTD_freeCCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), cctx)
end

@testset "Prepared dictionary parameters follow libzstd's CDict" begin
    # libzstd sizes a CDict's parameter row for the dictionary + ~500 bytes, and
    # small inputs use its strategy and search parameters: with a small
    # dictionary the <= 16 KiB row, where level 5 is lazy rather than greedy
    train = [jrec(i) for i in 1:600]
    dbytes = train_dictionary(train; dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    dlen = length(Zstandard.dictionary_content(dict))
    for level in (1, 3, 5, 9, 12, 19)
        row = Zstandard.Encoder.compression_parameters(level, dlen + 500)
        p = prepare_dictionary(dict; level).params
        @test p.strategy == row.strategy
        @test (p.min_match, p.search_log, p.target_length) == (row.min_match, row.search_log, row.target_length)
    end
    @test prepare_dictionary(dict; level=5).params.strategy == Zstandard.Encoder.S_LAZY
    # level 5 with this dictionary: within 1% of libzstd (was 2.1% larger as greedy)
    recs = [jrec(i) for i in 3001:3200]
    pd = prepare_dictionary(dict; level=5)
    cctx = ccall((:ZSTD_createCCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    dst = Vector{UInt8}(undef, 4096)
    c = sum(recs) do r
        Int(ccall((:ZSTD_compress_usingDict, Zstd_jll.libzstd), Csize_t,
                  (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Cint),
                  cctx, dst, length(dst), r, length(r), dbytes, length(dbytes), 5))
    end
    ccall((:ZSTD_freeCCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), cctx)
    jl = sum(r -> length(compress(r; dict=pd)), recs)
    @test jl <= 1.01 * c
    @test all(r -> decompress(compress(r; dict=pd); dict) == r, recs[1:20])
end

# binary records: chunks of a shared library (every byte value occurs)
function bin_records(n, seed)
    lib = read(Zstd_jll.libzstd_path)
    x = UInt64(seed)
    map(1:n) do _
        x = x * 6364136223846793005 + 1442695040888963407
        o = Int((x >> 33) % (length(lib) - 1000)) + 1
        lib[o:o + 300 + Int((x >> 20) % 500)]
    end
end

function libzstd_sizes(recs, dbytes, level)
    cctx = ccall((:ZSTD_createCCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    dst = Vector{UInt8}(undef, 1 << 14)
    s = sum(recs) do r
        Int(ccall((:ZSTD_compress_usingDict, Zstd_jll.libzstd), Csize_t,
                  (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Cint),
                  cctx, dst, length(dst), r, length(r), dbytes, length(dbytes), level))
    end
    ccall((:ZSTD_freeCCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), cctx)
    return s
end

@testset "Small literal sections with a dictionary's valid table: one stream" begin
    # libzstd's ZSTD_compressLiterals: while the previous Huffman table is a
    # dictionary's that codes every byte value (HUF_repeat_valid), literal
    # sections under 1 KiB use one stream instead of four with a jump table
    dbytes = train_dictionary(bin_records(400, 1); dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    recs = bin_records(200, 2)
    for level in (1, 3, 6, 19)
        pd = prepare_dictionary(dict; level)
        cc = Zstandard.Encoder.CompressionContext()
        Zstandard.Encoder.use_prepared!(cc, pd, 600)
        @test cc.huf_prev_valid
        four = 0; big = 0
        frames = [compress(r; dict=pd) for r in recs]
        for f in frames
            p = Zstandard.frame_header(f).header_size + 4
            lt = f[p] & 3
            lt >= 2 || continue
            n = (Int(f[p]) | Int(f[p + 1]) << 8 | Int(f[p + 2]) << 16) >> 4 & 0x3FF
            n >= 256 && (big += 1)
            ((f[p] >> 2) & 3) != 0 && (four += 1)
        end
        @test big > 0 && four == 0
        @test all(i -> decompress(frames[i]; dict) == recs[i], eachindex(recs))
        @test sum(length, frames) <= libzstd_sizes(recs, dbytes, level)
    end
    # without a dictionary (or once a block built its own table): four streams from 256
    cc = Zstandard.Encoder.CompressionContext()
    Zstandard.Encoder.reset_context!(cc, Zstandard.Encoder.compression_parameters(3, 1000), 3)
    @test !cc.huf_prev_valid
end

@testset "Skipped far 4-byte dictionary matches (fast, dfast)" begin
    # a skipped match leaves the next position already in the long table: the
    # search must not then match a position with itself (offset 0)
    dbytes = train_dictionary(bin_records(400, 3); dict_size=8 * 1024)
    dict = parse_dictionary(dbytes)
    recs = bin_records(300, 4)
    for level in (-1, 1, 2, 3, 4)
        pd = prepare_dictionary(dict; level)
        frames = [compress(r; dict=pd) for r in recs]
        @test all(i -> decompress(frames[i]; dict) == recs[i], eachindex(recs))
        @test all(i -> libzstd_decode(frames[i], dbytes) == recs[i], 1:25)
        @test sum(length, frames) <= libzstd_sizes(recs, dbytes, level)
    end
end

@testset "Hash chains for small windows (greedy to lazy2)" begin
    E = Zstandard.Encoder
    # libzstd's CDict uses hash chains below a 16 KiB window, and so do the
    # inputs using it: records starting alike reach every earlier record, where
    # rows keep only the latest few and miss longer matches (4% larger at
    # levels 4 and 6 with rows of 16)
    dbytes = train_dictionary([jrec(i) for i in 1:400]; dict_size=4 * 1024)
    dict = parse_dictionary(dbytes)
    recs = [jrec(i) for i in 100001:100300]
    mid = reduce(vcat, [jrec(i) for i in 900:1100])[1:20_000]
    big = reduce(vcat, [jrec(i) for i in 900:1400])                # > the prepared window
    for level in (4, 5, 6, 7)
        pd = prepare_dictionary(dict; level)
        @test pd.hc
        frames = [compress(r; dict=pd) for r in recs]
        @test all(i -> decompress(frames[i]; dict) == recs[i], eachindex(recs))
        @test all(i -> libzstd_decode(frames[i], dbytes) == recs[i], 1:20)
        @test sum(length, frames) <= 1.005 * libzstd_sizes(recs, dbytes, level)
        for x in (mid, big)
            c = compress(x; dict=pd)
            @test decompress(c; dict) == x && libzstd_decode(c, dbytes) == x
        end
        cc = E.CompressionContext()
        E.compress_frame!(cc, mid, level; dict=pd)
        # chains whether attached or copied (greedy copies above 16 KiB)
        @test cc.hc && cc.attached == (length(mid) <= E.attach_cutoff(pd.params))
        @test !E.use_prepared(pd, length(big), nothing)
        @test compress(big; dict=pd) == compress(big; level, dict)
    end
    # larger dictionaries, and inputs over 16 KiB, keep libzstd's rows
    dbig = parse_dictionary(train_dictionary([jrec(i) for i in 1:2000]; dict_size=32 * 1024))
    @test !prepare_dictionary(dbig; level=5).hc
    cc = E.CompressionContext()
    small = reduce(vcat, [jrec(i) for i in 1:200])
    for level in (4, 5, 6, 7, 8)
        for (x, hc) in ((small[1:300], true), (small[1:16_384], true), (small[1:16_385], false), (small, false))
            c = E.compress_frame!(cc, x, level)
            @test cc.hc == hc
            @test decompress(c) == x && libzstd_decode(c, UInt8[]) == x
        end
    end
    # Tuning.small_window_hash_chains = false: rows everywhere
    old = E.set_tuning!(E.Tuning(small_window_hash_chains=false))
    try
        @test !prepare_dictionary(dict; level=5).hc
        E.compress_frame!(cc, small[1:300], 5)
        @test !cc.hc
        @test decompress(compress(recs[1]; dict=prepare_dictionary(dict; level=5)); dict) == recs[1]
    finally
        E.set_tuning!(old)
    end
    # the chain wraps: inputs far longer than 2^chain_log stay correct
    x = reduce(vcat, [jrec(i) for i in 1:150])[1:16_000]
    for strategy in (:greedy, :lazy, :lazy2)
        c = compress(x; level=6, chain_log=6, hash_log=8, search_log=6, strategy)
        @test decompress(c) == x && libzstd_decode(c, UInt8[]) == x
    end
end
