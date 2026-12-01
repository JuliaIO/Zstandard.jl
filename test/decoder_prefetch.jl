using Zstandard
using Zstandard: ZstandardSequence, compress_sequences, ZstandardDecompressorStream
using Test
using Zstd_jll
using Random

# The prefetching sequence executor (libzstd's ZSTD_decompressSequencesLong)
const DEC = Zstandard.Decoder

function with_prefetch(f, mode)
    old = DEC.PREFETCH_DECODER[]
    DEC.PREFETCH_DECODER[] = mode
    try f() finally DEC.PREFETCH_DECODER[] = old end
end

function libzstd_decompress(frame::Vector{UInt8}, n::Int)
    out = Vector{UInt8}(undef, n)
    dctx = ccall((:ZSTD_createDCtx, Zstd_jll.libzstd), Ptr{Cvoid}, ())
    ccall((:ZSTD_DCtx_setParameter, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid}, Cint, Cint), dctx, 100, 31)
    r = ccall((:ZSTD_decompressDCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t),
              dctx, out, n, frame, length(frame))
    ccall((:ZSTD_freeDCtx, Zstd_jll.libzstd), Csize_t, (Ptr{Cvoid},), dctx)
    @assert ccall((:ZSTD_isError, Zstd_jll.libzstd), Cuint, (Csize_t,), r) == 0
    return resize!(out, r)
end

# short matches at random offsets up to `reach` back, after `reach` random bytes
function far_matches(rng, reach, total)
    d = rand(rng, UInt8, reach); seqs = ZstandardSequence[]
    lead = reach
    while length(d) < total
        ll = rand(rng, 0:3); append!(d, rand(rng, UInt8, ll))
        ml = rand(rng, 8:40); off = rand(rng, ml + 1:length(d) - 1)
        s = length(d) - off
        for k in 1:ml; push!(d, d[s + k]); end
        push!(seqs, ZstandardSequence(off, ll + lead, ml)); lead = 0
    end
    return d, compress_sequences(d, seqs; level=1, validate=false)
end

@testset "Prefetching sequence decoder" begin
    # libzstd's rule: > 16 MiB of history, > 8 sequences, and offsets with > 22
    # extra bits in at least 7/256 of the offset table
    tab(nlong, log) = [DEC.fse_entry(0, 0, i <= nlong ? 23 : 10, 0) for i in 1:(1 << log)]
    buf = zeros(UInt8, 16)
    GC.@preserve buf begin
        h = pointer(buf)
        @test DEC.use_prefetch_decoder(h + (1 << 24) + 1, h, nothing, 9, tab(7, 8))
        @test DEC.use_prefetch_decoder(h + (1 << 24) + 1, h, nothing, 9, tab(2, 6))     # 8/256
        @test !DEC.use_prefetch_decoder(h + (1 << 24) + 1, h, nothing, 9, tab(6, 8))
        @test !DEC.use_prefetch_decoder(h + (1 << 24), h, nothing, 9, tab(7, 8))
        @test !DEC.use_prefetch_decoder(h + (1 << 24) + 1, h, nothing, 8, tab(7, 8))
        @test with_prefetch(() -> DEC.use_prefetch_decoder(h, h, nothing, 9, tab(0, 5)), :always)
        @test !with_prefetch(() -> DEC.use_prefetch_decoder(h + (1 << 24) + 1, h, nothing, 9, tab(7, 8)), :never)
    end

    # a frame where it is chosen (32 MiB reach): same output with each executor
    rng = MersenneTwister(11)
    d, f = far_matches(rng, 24 << 20, 30 << 20)
    @test decompress(f) == d
    @test with_prefetch(() -> decompress(f), :never) == d
    @test libzstd_decompress(f, length(d)) == d

    # every path forced through it: levels, block sizes, dictionaries (matches
    # reaching into the dictionary), streams, few sequences per block
    text = Vector{UInt8}(repeat("prefetching sequence decoder: the quick brown fox jumps over the lazy dog. ", 4000))
    mixed = vcat(text, rand(rng, UInt8, 50_000), text[1:70_000])
    recs = [Vector{UInt8}("{\"id\":$i,\"name\":\"user$(i % 37)\",\"score\":$(i * 7 % 100)}") for i in 1:400]
    dict = parse_dictionary(train_dictionary(recs[1:300]; dict_size=4096))
    with_prefetch(:always) do
        for level in (-5, 1, 3, 9, 19), x in (mixed, text[1:20], text[1:3000])
            c = compress(x; level)
            @test decompress(c) == x
            @test read(ZstandardDecompressorStream(IOBuffer(c))) == x
        end
        for r in recs[301:end]
            @test decompress(compress(r; dict); dict) == r
        end
        big = reduce(vcat, recs[301:end])
        @test decompress(compress(big; dict, level=19); dict) == big
        @test decompress(compress(mixed; long=true, level=3)) == mixed
        # corrupted frames still fail cleanly
        c = compress(mixed; level=3)
        for i in 1:200
            bad = copy(c); j = rand(rng, 20:length(bad)); bad[j] ⊻= rand(rng, 0x01:0xff)
            r = try decompress(bad) catch e; e end
            @test r isa ZstandardError || r isa Vector{UInt8}
        end
    end
    @test DEC.PREFETCH_DECODER[] === :auto
end
