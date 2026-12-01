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
        @test treeless > length(recs) ÷ 2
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
