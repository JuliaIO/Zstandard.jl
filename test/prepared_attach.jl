using Zstandard
using Zstandard: prepare_dictionary, ZstandardCompressionContext, compress!
using Test
using Zstd_jll

# Prepared dictionaries searched in place ("attached") for small inputs, instead
# of copying their tables into the context: fast and dfast up to 8 KiB, greedy
# 16 KiB, lazy, lazy2 and btlazy2 32 KiB (the optimal parser still copies).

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
    for level in (-5, -1, 1, 2, 3, 4, 5, 6, 9, 11, 12, 13)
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
        # attached only for small inputs (that fit the prepared window), and
        # not for the optimal parser
        @test cc.attached == (length(d) <= Zstandard.Encoder.attach_cutoff(pd.params) &&
                              Zstandard.Encoder.use_prepared(pd, length(d), nothing))
        @test decompress(c; dict=Zstandard.ZstandardDictionary(pd)) == d
        # and plain compression in between
        @test decompress(Zstandard.Encoder.compress_frame!(cc, d, 3)) == d
        @test !cc.attached
    end

    # streams: pledged, and unpledged (decided when the stream finishes)
    for level in (3, 6, 12), d in (jrec(9000), big[1:8000], big[1:30000], big), pledged in (nothing, length(d))
        pd = prepare_dictionary(dict; level)
        io = IOBuffer()
        s = ZstandardCompressorStream(io; dict=pd, pledged_size=pledged, close_io=false)
        write(s, d); close(s)
        c = take!(io)
        @test decompress(c; dict) == d
        @test libzstd_decode(c, dbytes) == d
    end
end
