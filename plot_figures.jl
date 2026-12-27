# Preferred plotting entry point (Plots.jl, GR, LaTeXStrings).
# From the project directory: julia --project=. code/plot_figures.jl
# Reads the numerical CSV arrays, never reads the PDFs.
ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")
using Plots, LaTeXStrings, DelimitedFiles
using Plots.PlotMeasures

gr()
default(framestyle = :box, grid = false, fontfamily = "Computer Modern",
        guidefontsize = 16, tickfontsize = 14, legendfontsize = 14,
        linewidth = 2)
default(size = (560, 450), margin = 4mm, titlefontsize = 16,
        legend_background_color = :transparent,
        legend_foreground_color = :transparent, tick_direction = :in)

const ROOT = dirname(@__DIR__)
const DATA = joinpath(ROOT, "data")
const OUT = joinpath(ROOT, "figures")
mkpath(OUT)
const ORDER_GRADIENT = cgrad(["#a4cce3", "#4a9dbf", "#176986", "#12345a"])
const PALETTE = ["#1c6090", "#bc5d26", "#168570"]
const MARKERS = [:circle, :rect, :utriangle]
const QLABEL = L"Q=\|A_\lambda\|^2"
const FULLLABEL = L"Q_{\mathrm{full}}"

function load_data(stem)
    a, h = readdlm(joinpath(DATA, stem * ".csv"), ',', Float64; header=true)
    names = String.(vec(h))
    return a, names
end
write_pdf(p, name) = savefig(p, joinpath(OUT, name * ".pdf"))

function agp_panel(stem, xlabel, title; terminal=nothing)
    a, names = load_data(stem)
    orders = [parse(Int, name[2:end]) for name in names[3:end]]
    selected = findall(n -> isnothing(terminal) || n <= terminal, orders)
    p = plot(; xlabel, ylabel=QLABEL, title, legend=:topright,
             legend_columns=length(selected)>=6 ? 2 : 1,
             xlims=extrema(a[:,1]), ylims=(0,1.08*maximum(a[:,2])))
    for (j, i) in enumerate(selected)
        c = ORDER_GRADIENT[(j-1)/max(length(selected)-1,1)]
        plot!(p, a[:,1], a[:,i+2]; color=c, label=latexstring("N=",orders[i]))
    end
    label = isnothing(terminal) ? FULLLABEL :
            latexstring(raw"Q_{\mathrm{full}}\ (N\geq ",terminal,")")
    plot!(p, a[:,1], a[:,2]; color=:black, linestyle=:dash, linewidth=1.8, label)
    if isnothing(terminal) && "N139" in names
        i = findfirst(==("N139"), names)
        scatter!(p, a[1:16:end,1], a[1:16:end,i]; markercolor=:transparent,
                 markerstrokecolor=ORDER_GRADIENT[1.0], markersize=2.2, label="")
    end
    write_pdf(p, stem)
end

agp_panel("AGPIntIsing10", L"h", L"L=10")
agp_panel("XXZ06",L"\Delta",L"L=6";terminal=104)
agp_panel("XXZ08",L"\Delta",L"L=8")
for S in [10,30]
    agp_panel("LMG$(S)V2",L"J",latexstring("S=",S))
end
agp_panel("AGPChaIsing062",L"h_x",L"L=6")
agp_panel("AGPChaIsing082",L"h_x",L"L=8")

a,_ = load_data("4bodyAGP")
p = plot(a[:,1],a[:,3]; xlabel=L"\lambda",ylabel=QLABEL,label=L"\mathrm{Krylov\ solution}",
         color=PALETTE[1],legend=:topright,ylims=(0,1.1*maximum(a[:,2])))
scatter!(p,a[1:12:end,1],a[1:12:end,2]; label=L"\mathrm{Direct\ evaluation}",markersize=2.8,
         markercolor=:white,markerstrokecolor=:black)
write_pdf(p,"4bodyAGP")

p=plot(;xlabel=L"n",ylabel=L"b_n",legend=:bottomright,xlims=(0,20),ylims=(-0.2,5.5))
for (i,L) in enumerate([10])
    a,_=load_data("TFIM_b$(L)")
    scatter!(p,a[:,1],a[:,2]; label=latexstring("L=",L),markershape=:circle,
             markercolor=PALETTE[i],markerstrokecolor=PALETTE[i],
             markerstrokewidth=1.2,markersize=[5.4,4,2.3][i])
end
write_pdf(p,"AGPIntIsingLanczos10")

for S in [10,30]
    p=plot(;xlabel=L"n",ylabel=L"b_n",title=latexstring("S=",S),xscale=:log10,
           legend=:topleft,ylims=(0,1.8))
    for (i,J) in enumerate(["0.25","0.5","1"])
        a,_=load_data("LMG_b$(S)_$(J)")
        scatter!(p,a[:,1],a[:,2];label=[L"J=1/4",L"J=1/2",L"J=1"][i],
                 color=PALETTE[i],markershape=MARKERS[i],markersize=S==30 ? 1.7 : 2.6,
                 markerstrokewidth=0,alpha=0.85)
    end
    write_pdf(p,"LMGS$(S)Lanczos")
end
p=plot(;xlabel=L"n",ylabel=L"b_n",title=L"L=8",xscale=:log10,legend=:bottomleft,ylims=(0,18))
for (i,J) in enumerate(["0.5","1","2"])
    a,_=load_data("XXZ_b$(J)")
    scatter!(p,a[:,1],a[:,2];label=[L"\Delta=1/2",L"\Delta=1",L"\Delta=2"][i],
             color=PALETTE[i],markershape=MARKERS[i],markersize=1.8,markerstrokewidth=0,alpha=0.85)
end
write_pdf(p,"XXZLanczos08_logn")

for (stem,title) in [("AGPToy1",L"b_n\sim\sqrt{n}"),("AGPToy2",L"b_n\sim n")]
    a,_=load_data(stem)
    p=plot(a[:,1],a[:,2];xlabel=L"L",ylabel=L"Q(\mu_L)/L",title,yscale=:log10,
           label=L"\mathrm{AGP}",color=PALETTE[1],legend=:bottomright,xlims=(2,200),
           inset=(1,bbox(0.09,0.08,0.39,0.34,:top,:left)))
    plot!(p,a[:,1],a[:,3];color=PALETTE[2],linestyle=:dash,label=L"\mathrm{Leading\ asymptote}")
    plot!(p,a[1:9,1],a[1:9,2];subplot=2,color=PALETTE[1],label="",yscale=:log10,
          framestyle=:box,grid=false,tickfontsize=10,xticks=[2,6,10],xlims=(2,10),
          linewidth=1.5,legend=false,background_color_subplot=:white)
    plot!(p,a[1:9,1],a[1:9,3];subplot=2,color=PALETTE[2],linestyle=:dash,label="",linewidth=1.5)
    write_pdf(p,stem)
end

a,_=load_data("AGPToy3SU2")
p=plot(a[:,1],a[:,2];xlabel=L"L",ylabel=L"Q_L(\mu_L)/L",title=L"SU(2),\ \alpha=1",
       color=PALETTE[1],yscale=:log10,legend=false,xlims=(2,200))
scatter!(p,a[1:3:end,1],a[1:3:end,2];color=PALETTE[1],markersize=1.8,markerstrokewidth=0,label="")
write_pdf(p,"AGPToy3SU2")

a,_=load_data("OscillatoryLanczos")
p=plot(;xlabel=L"n",ylabel=L"b_n",legend=:bottomleft,xlims=(0,26),ylims=(2.65,4.6),
       inset=(1,bbox(0.48,0.10,0.49,0.46,:bottom,:left)))
for (i,lab) in enumerate([L"J_0(4t)^2+J_1(4t)^2",L"J_0(4t)^2"])
    scatter!(p,a[:,1],a[:,i+1];color=PALETTE[i],markershape=MARKERS[i],markersize=3,
             markerstrokewidth=0,label=lab)
    scatter!(p,a[4:end,1],a[4:end,i+1];subplot=2,color=PALETTE[i],markershape=MARKERS[i],
             markersize=2,markerstrokewidth=0,label="",legend=false,grid=false,framestyle=:box,
             xlims=(3.5,25.5),ylims=(3.84,4.16),xticks=[5,15,25],tickfontsize=10,
             background_color_subplot=:white)
end
write_pdf(p,"OscillatoryLanczos")
println("Wrote the revised figure PDFs to ",OUT)
