# Reproduce the new TFIM and XXZ data in Julia, without external packages.
# julia --project=. code/compute_chains.jl
# Uses symmetry-resolved spectral Lanczos and a symmetric tridiagonal solve.
using LinearAlgebra, DelimitedFiles
BLAS.set_num_threads(1)
const DATADIR = joinpath(dirname(@__DIR__), "data")
mkpath(DATADIR)

function save_data(stem, headers, data)
    open(joinpath(DATADIR, stem*".csv"), "w") do io
        println(io, join(headers, ","))
        writedlm(io, data, ',')
    end
end

function tfim_spectrum(L, h)
    k = (1:L-1) .* (π/L)
    r2 = @. 1+h^2-2h*cos(k)
    w = @. 4sqrt(r2)
    p = @. sin(k)^2/(L*r2)
    return vcat(0.0,w,-w), vcat(max(0.0,1-sum(p)),p/2,p/2)
end

# Computational-basis action of the open XXZ chain, with eigenvalues ±1
# for Pauli z and exchange amplitude 2 for opposite nearest-neighbor spins.
function xxz_operators(L)
    D = 1<<L
    H0 = zeros(D,D)
    V = zeros(D,D)
    for i in 0:D-1, j in 0:L-2
        opposite = ((i>>j)&1) != ((i>>(j+1))&1)
        V[i+1,i+1] += opposite ? -1 : 1
        if opposite
            H0[(i ⊻ (3<<j))+1,i+1] += 2
        end
    end
    H0,V
end
function reflect_bits(i,L)
    r=0
    for j in 0:L-1
        r = (r<<1) | ((i>>j)&1)
    end
    r
end

# Magnetization and reflection sectors, plus global spin inversion at
# zero magnetization. Negative magnetization sectors duplicate positive ones.
function xxz_blocks(L)
    H0,V=xxz_operators(L)
    D=1<<L
    blocks=Tuple{Matrix{Float64},Matrix{Float64},Int}[]
    covered=0
    for nm in 0:L÷2
        zero_magnetization = nm==L÷2
        mult = zero_magnetization ? 1 : 2
        states=[i for i in 0:D-1 if count_ones(i)==nm]
        for r in (1,-1), f in (zero_magnetization ? (1,-1) : (1,))
            seen=Set{Int}()
            basis=Vector{Vector{Float64}}()
            for i in states
                i in seen && continue
                v=zeros(D)
                for a in 0:1, b in (zero_magnetization ? (0:1) : (0:0))
                    j = a==0 ? i : reflect_bits(i,L)
                    b==1 && (j = j ⊻ (D-1))
                    push!(seen,j)
                    v[j+1] += r^a*f^b
                end
                n=norm(v)
                n>0 && push!(basis,v/n)
            end
            isempty(basis) && continue
            T=hcat(basis...)
            covered += mult*size(T,2)
            push!(blocks,(T'*H0*T,T'*V*T,mult))
        end
    end
    @assert covered==D
    blocks
end

function xxz_spectrum(blocks,h; gap_tol=1e-10, weight_tol=1e-27)
    w=Float64[]; p=Float64[]
    for (H0,V,mult) in blocks
        E,U=eigen(Symmetric(H0+h*V))
        F=U'*V*U
        d=length(E)
        for j in 2:d, i in 1:j-1
            push!(w,E[j]-E[i]); push!(p,mult*F[i,j]^2)
        end
        push!(w,0.0); push!(p,mult*sum(abs2,diag(F))/2)
    end
    order=sortperm(w)
    w=w[order]; p=p[order]
    freq=Float64[]; mass=Float64[]
    # Consolidate adjacent numerical copies of each distinct gap.
    i=1
    while i<=length(w)
        j=i
        while j<length(w) && w[j+1]-w[j]<=gap_tol
            j+=1
        end
        P=sum(@view p[i:j])
        if P>weight_tol
            W=dot(@view(w[i:j]),@view(p[i:j]))/P
            push!(freq,W<gap_tol ? 0.0 : W); push!(mass,P)
        end
        i=j+1
    end
    pos=freq .> 0
    ww=vcat(freq,-freq[pos]); pp=vcat(mass .* ifelse.(pos,1.0,2.0),mass[pos])
    return ww,pp/sum(pp)
end

function lanczos(w,p,nmax; tolerance=1e-10)
    active=p .> 0
    w=w[active]; p=p[active]; p=p/sum(p)
    nsteps=min(nmax,length(w))
    Q=zeros(length(w),nsteps+1)
    Q[:,1].=sqrt.(p)
    b=Float64[]
    for n in 1:nsteps
        r=w .* view(Q,:,n)
        if n>1
            r .-= b[end] .* view(Q,:,n-1)
        end
        U=view(Q,:,1:n)
        # Twice-repeated classical Gram-Schmidt is used for this small problem.
        for _ in 1:2
            r .-= U*(U'*r)
        end
        bn=norm(r)
        push!(b,bn<tolerance ? 0.0 : bn)
        b[end]==0 && break
        Q[:,n+1].=r/bn
    end
    b
end

function truncation_norm(b,mu,N)
    # The actual odd-sector size is used after exact termination.
    n=min(N,length(b)÷2-1)
    n<0 && return 0.0
    bb=view(b,1:2n+2)
    diagonal=bb[1:2:end].^2+bb[2:2:end].^2 .+ mu^2
    offdiag=bb[2:2:end-2].*bb[3:2:end-1]
    rhs=zeros(n+1); rhs[1]=bb[1]
    solution=SymTridiagonal(diagonal,offdiag)\rhs
    sum(abs2,solution)
end

function generate(stem, model, L, orders)
    grid = range(0,3,length=301)
    blocks = model==:xxz ? xxz_blocks(L) : nothing
    mu=L*2.0^(-L)
    out=zeros(length(grid),2+length(orders))
    for (i,h) in enumerate(grid)
        w,p=model==:xxz ? xxz_spectrum(blocks,h) : tfim_spectrum(L,h)
        full=sum(@. p*(w/(w^2+mu^2))^2)
        b=lanczos(w,p,2maximum(orders)+2)
        out[i,1]=h; out[i,2]=full
        for (j,N) in enumerate(orders)
            out[i,j+2]=truncation_norm(b,mu,N)
        end
        @assert all(diff(out[i,3:end]).>=-1e-10)
        @assert out[i,end]<=full+1e-10
    end
    save_data(stem,vcat(["x","full"],["N$n" for n in orders]),out)
    err=maximum(abs.(out[:,end]-out[:,2])./out[:,2])
    println(stem, ": maximum grid relative error at final order = ",err)
    if model==:tfim || model==:xxz && L==6
        @assert err<1e-10
    end
    return out
end

# Mixed-field Ising Hamiltonian in real translation/reflection sectors.
function mixed_blocks(L)
    D=1<<L; H=zeros(D,D); V=zeros(D,D); T=zeros(D,D); R=zeros(D,D)
    hz=(1+sqrt(5.0))/4
    for i in 0:D-1
        T[((i<<1)&(D-1) | (i>>(L-1)))+1,i+1]=1
        R[reflect_bits(i,L)+1,i+1]=1
        for j in 0:L-1
            z=1-2*((i>>j)&1); zn=1-2*((i>>mod(j+1,L))&1)
            H[i+1,i+1]+=z*zn+hz*z
            V[(i ⊻ (1<<j))+1,i+1]+=1
        end
    end
    E,U=eigen(Symmetric(T+T'+sqrt(2.0)*R))
    cuts=vcat(1,findall(diff(E).>1e-9).+1,D+1)
    blocks=Tuple{Matrix{Float64},Matrix{Float64},Int}[]
    for j in 1:length(cuts)-1
        B=U[:,cuts[j]:cuts[j+1]-1]; h=B'*H*B; v=B'*V*B
        @assert norm(H*B-B*h)<1e-10 && norm(V*B-B*v)<1e-10
        push!(blocks,(h,v,1))
    end
    blocks
end

# Direct odd-sector Lanczos on squared frequencies, with spectral weights
# proportional to omega^2. This is equivalent to the projected L^2 matrix.
function odd_values(w,p,mu,orders)
    full=sum(@. p*(w/(w^2+mu^2))^2)
    pos=w.>0; x=w[pos].^2; weight=2 .* p[pos] .* x
    normseed=sqrt(sum(weight)); nmax=min(maximum(orders)+1,length(x))
    Q=zeros(length(x),nmax); Q[:,1].=sqrt.(weight)./normseed
    diag=Float64[]; off=Float64[]
    for j in 1:nmax
        q=view(Q,:,j); r=x.*q
        j>1 && (r.-=off[end].*view(Q,:,j-1))
        a=dot(q,r); push!(diag,a); r.-=a.*q
        U=view(Q,:,1:j)
        for _ in 1:2
            r.-=U*(U'*r)
        end
        b=norm(r)
        (b<1e-10 || j==nmax) && break
        push!(off,b); Q[:,j+1].=r./b
    end
    diag .+= mu^2
    result=[full]
    for N in orders
        n=min(N+1,length(diag)); rhs=zeros(n); rhs[1]=normseed
        sol=SymTridiagonal(diag[1:n],off[1:n-1])\rhs
        push!(result,sum(abs2,sol))
    end
    result
end

function generate_mixed(L)
    orders=[3,11,15,23,31,39,89,139]
    grid=range(0,3,length=L==8 ? 601 : 301); blocks=mixed_blocks(L)
    mu=L*2.0^(-L); out=zeros(length(grid),2+length(orders))
    for (i,h) in enumerate(grid)
        w,p=xxz_spectrum(blocks,h)
        out[i,:]=vcat(h,odd_values(w,p,mu,orders))
        @assert all(diff(out[i,3:end]).>=-1e-10)
        @assert out[i,end]<=out[i,2]+1e-10
    end
    save_data("AGPChaIsing"*lpad(string(L),2,'0')*"2",vcat(["x","full"],["N$n" for n in orders]),out)
    println("mixed L=",L," max relative error ",maximum(abs.(out[:,end]-out[:,2])./out[:,2]))
end

function main()
    L=10
    generate("AGPIntIsing10",:tfim,L,collect(0:L-2))
    w,p=tfim_spectrum(L,1.0); b=lanczos(w,p,2L-1)
    @assert length(b)==2L-1 && b[end]==0.0
    save_data("TFIM_b10",["n","b"],hcat(1:length(b),b))
    generate("XXZ06",:xxz,6,[0,3,7,15,31,69,89,139])
    a=generate("XXZ08",:xxz,8,[3,7,15,31,49,69,89,139])
    @assert isapprox(a[16,2],0.204813762003020277;rtol=1e-10)
    @assert isapprox(a[16,end],0.20391603871199094;rtol=1e-7)
    generate_mixed(6); generate_mixed(8)
end
main()
