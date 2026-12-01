# Small-record dictionary compression vs libzstd (ZSTD_compress_usingCDict):
# five record types (two JSON formats, log lines, Julia source and binary
# chunks) x dictionary sizes x levels. Prints one line per case:
#   set dict_size level bytes_Zstandard.jl bytes_libzstd
#   julia --project=<env with Zstandard and Zstd_jll> test/benchmark/dict_sweep.jl
using Zstandard, Zstd_jll
const L = Zstd_jll.libzstd
function corpus_text()
    base = joinpath(Sys.BINDIR, Base.DATAROOTDIR, "julia", "base")
    io = IOBuffer()
    for (root, _, files) in walkdir(base), f in sort(files)
        endswith(f, ".jl") && write(io, read(joinpath(root, f)))
    end
    take!(io)
end
function corpus_binary()
    libdir = joinpath(Sys.BINDIR, Base.LIBDIR, "julia")
    f = first(filter(f -> startswith(f, "libjulia-internal.so") && !islink(joinpath(libdir, f)), readdir(libdir)))
    read(joinpath(libdir, f))
end
const TEXT = corpus_text()[1:4<<20]
const BIN = corpus_binary()
lcg(seed) = (x = Ref(UInt64(seed)); () -> (x[] = x[] * 6364136223846793005 + 1442695040888963407; x[] >> 33))
function sets()
    r = lcg(7)
    pick(v) = v[r() % length(v) + 1]
    jsonA(i) = Vector{UInt8}("{\"id\":$(i),\"user\":\"user$(i % 97)\",\"email\":\"u$(i)@example.com\",\"active\":$(isodd(i)),\"score\":$(i * 37 % 1000),\"tags\":[\"t$(i % 7)\",\"t$(i % 11)\"],\"note\":\"record number $(i) of the sample set\"}")
    jsonB(i) = Vector{UInt8}("{\"order\":$(100000 + i),\"customer\":{\"name\":\"$(pick(["Ada","Grace","Linus","Ken","Barbara","Edsger"])) $(pick(["Smith","Jones","Brown","Lee","Garcia"]))\",\"tier\":\"$(pick(["gold","silver","bronze"]))\"},\"items\":[" * join(["{\"sku\":\"SKU-$(r() % 5000)\",\"qty\":$(1 + r() % 5),\"price\":$(r() % 10000 / 100)}" for _ in 1:(1 + r() % 4)], ",") * "],\"status\":\"$(pick(["paid","shipped","pending","refunded"]))\"}")
    logl(i) = Vector{UInt8}(join(["2026-11-$(10 + r() % 20)T$(lpad(r() % 24, 2, '0')):$(lpad(r() % 60, 2, '0')):$(lpad(r() % 60, 2, '0')).$(lpad(r() % 1000, 3, '0'))Z $(pick(["INFO","INFO","INFO","WARN","ERROR","DEBUG"])) [worker-$(r() % 16)] $(pick(["GET","POST","PUT"])) /api/v1/$(pick(["users","orders","items","sessions"]))/$(r() % 100000) status=$(pick([200,200,200,201,404,500])) latency=$(r() % 900)ms bytes=$(r() % 50000)" for _ in 1:3], "\n"))
    src = TEXT
    srcchunk(i) = (o = 1 + (r() % (length(src) - 3000)); src[o:o + 200 + r() % 800])
    bin = BIN
    binchunk(i) = (o = 1 + (r() % (length(bin) - 2000)); bin[o:o + 300 + r() % 500])
    Dict("jsonA" => jsonA, "jsonB" => jsonB, "log" => logl, "src" => srcchunk, "bin" => binchunk)
end
const SETS = sets()
fctx = ccall((:ZSTD_createCCtx, L), Ptr{Cvoid}, ())
dst = Vector{UInt8}(undef, 8192)
cfr(r, cd) = Int(ccall((:ZSTD_compress_usingCDict, L), Csize_t, (Ptr{Cvoid}, Ptr{UInt8}, Csize_t, Ptr{UInt8}, Csize_t, Ptr{Cvoid}), fctx, dst, length(dst), r, length(r), cd))
levels = (-1, 1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 16, 19)
println("set dsize level jl C")
for name in sort(collect(keys(SETS))), dsize in (4096, 8192, 16384, 65536, 112640)
    gen = SETS[name]
    ntrain = max(400, dsize ÷ 40)
    train = [gen(i) for i in 1:ntrain]; test = [gen(100000 + i) for i in 1:300]
    dbytes = try train_dictionary(train; dict_size=dsize) catch; continue end
    dict = parse_dictionary(dbytes)
    for lvl in levels
        pd = Zstandard.prepare_dictionary(dict; level=lvl)
        cd = ccall((:ZSTD_createCDict, L), Ptr{Cvoid}, (Ptr{UInt8}, Csize_t, Cint), dbytes, length(dbytes), lvl)
        sj = sum(r -> length(compress(r; dict=pd)), test); sc = sum(r -> cfr(r, cd), test)
        ccall((:ZSTD_freeCDict, L), Csize_t, (Ptr{Cvoid},), cd)
        println(name, " ", dsize, " ", lvl, " ", sj, " ", sc)
    end
end
