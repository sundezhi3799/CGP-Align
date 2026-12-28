#!/usr/bin/env Rscript
options(device = function(...) grDevices::cairo_pdf(file = tempfile(fileext = ".pdf"), ...))

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(patchwork)
  library(scales)
})

read_csv <- function(file, show_col_types = FALSE, ...) read.csv(file, check.names = FALSE, stringsAsFactors = FALSE)
write_csv <- function(x, file, ...) write.csv(x, file, row.names = FALSE, na = "")
cli <- commandArgs(trailingOnly = TRUE)
script_arg <- grep("^--file=", commandArgs(), value = TRUE)[1]
base_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), winslash = "/"))
source(file.path(dirname(base_dir), "render.R"))
figure_dir <- if(length(cli)) cli[1] else file.path(base_dir,"exports")
dir.create(figure_dir,recursive=TRUE,showWarnings=FALSE)
font_family <- "Arial"
out_prefix <- file.path(figure_dir,"Supplementary_Figure_S5")
pal <- c(
  ink = "#17212E",
  muted = "#6F7B8A",
  grid = "#E6ECF2",
  cgp = "#0B4C78",
  gene = "#128A7D",
  smiles = "#7353A2",
  smiles2 = "#9B83BF",
  fingerprint = "#C96A3A",
  neutral = "#9AA7B4"
)

theme_set(
  theme_classic(base_size = 7.0, base_family = font_family) +
    theme(
      axis.line = element_line(linewidth = 0.32, colour = pal[["ink"]]),
      axis.ticks = element_line(linewidth = 0.28, colour = pal[["ink"]]),
      axis.title = element_text(size = 7, colour = pal[["ink"]]),
      axis.text = element_text(size = 6.7, colour = pal[["ink"]]),
      plot.title = element_text(face = "bold", size = 8.0, colour = pal[["ink"]],
                                margin = margin(b = 3)),
      strip.text = element_text(size = 6.6, face = "bold", colour = pal[["ink"]]),
      strip.background = element_blank(),
      panel.grid.major.x = element_line(linewidth = 0.25, colour = pal[["grid"]]),
      panel.grid.major.y = element_blank(),
      panel.grid.minor = element_blank(),
      legend.position = "none",
      plot.margin = margin(5, 8, 5, 8)
    )
)

fmt_pct <- function(x, digits = 1) sprintf(paste0("%.", digits, "f%%"), 100 * as.numeric(x))

panel_title <- function(letter, title) paste0(letter, "  ", title)

raw=read.csv(file.path(base_dir,'draws.csv'))
cv=read.csv(file.path(base_dir,'coverage.csv'))
keys=c('subset','modality','contrast','seed')
metrics=c('cross','within','chance','top1','w1','chance1')
d=merge(aggregate(raw[metrics],raw[keys],mean),cv,by=keys)
ref=merge(read.csv(file.path(base_dir,'per_run.csv')),d,by=keys,suffixes=c('.ref',''))
stopifnot(nrow(d)==21,nrow(ref)==21,all(sapply(metrics,function(k) max(abs(ref[[k]]-ref[[paste0(k,'.ref')]]))<1e-8)),all(table(interaction(raw[keys],drop=TRUE))==100))
d$positives=1
write.csv(d,file.path(figure_dir,'run_results.csv'),row.names=FALSE)
d$id=ifelse(d$contrast=='source','source',d$modality)
labs=c(compound='Compound',orf='ORF',crispr='CRISPR',source='Compound')

res=list()
for(j in 1:4){
 left=j%%2==1;top=j<=2
  ids=if(top)names(labs) else names(labs)[-2]
  for(i in seq_along(ids)){
   id=ids[i]
   a=d[d$id==id & d$subset==if(top)'all' else 'different',]
   stopifnot(nrow(a)==3)
   for(h in 1:3){
    k=if(left)c('w1','top1','chance1')[h] else c('within','cross','chance')[h]
    vals=a[[k]];mu=mean(vals);s=sd(vals)
    res[[length(res)+1]]<-data.frame(panel=letters[j],subset=a$subset[1],modality=a$modality[1],contrast=a$contrast[1],metric=k,mean_pct=mu,sd_pct=s,min_candidates=min(a$min_candidates),max_candidates=max(a$max_candidates),positives=1,min_entities=min(a$min_entities),max_entities=max(a$max_entities))

   }
  }
}
dat=do.call(rbind,res)
if(file.exists(file.path(base_dir,'figure_data.csv'))) stopifnot(isTRUE(all.equal(dat,read.csv(file.path(base_dir,'figure_data.csv')),tolerance=1e-10)))
write.csv(dat,file.path(figure_dir,'figure_data.csv'),row.names=FALSE)
make_panel=function(j){
 z=dat[dat$panel==letters[j],]
 dir_summary=z[!grepl("chance",z$metric),]
 lab=rep(c("Compound","ORF","CRISPR","Compound")[if(j<=2)1:4 else c(1,3,4)],each=2)
 within=dir_summary$metric %in% c('w1','within')
 dir_summary$route=ifelse(within,"Within","Across")
 centres=rev(seq_len(length(lab)/2))
 centres[centres>1]=centres[centres>1]+.52
 dir_summary$direction=rep(centres,each=2)+ifelse(within,.19,-.19)
 dir_summary$route=factor(dir_summary$route,levels=c("Within","Across","Random"))
 dir_summary$mean=dir_summary$mean_pct
 dir_summary$sd=dir_summary$sd_pct
 dir_random=data.frame(direction=centres,random_pct=z$mean_pct[grepl('chance',z$metric)])
 labels=lab[within]
 stopifnot(identical(unname(labels),unname(labs[ifelse(dir_summary$contrast[within]=="source","source",dir_summary$modality[within])])),nrow(dir_random)*2==nrow(dir_summary))
 mx=c(50,90,16,35)[j]
 stopifnot(all(dir_summary$mean+dir_summary$sd < mx))
p_a <- ggplot(dir_summary, aes(y = direction, x = mean, colour = route)) +
  geom_hline(yintercept=centres[centres>3]-.5,colour=pal[["grid"]],linewidth=.30) +
  annotate("text",x=-.715*mx,y=centres,label=labels,hjust=0,size=2.3,fontface="bold",colour=pal[["ink"]]) +
  geom_hline(yintercept=2.04,colour=pal[["neutral"]],linewidth=.25) +
  annotate("text",x=0,y=c(max(centres)+.65,1.69),label=c("Cross-batch","Cross-source"),
           hjust=0,size=2.4,fontface="bold",colour=pal[["ink"]]) +
  geom_point(data = dir_random, aes(y = direction, x = random_pct,colour="Random"),
             inherit.aes = FALSE, show.legend=FALSE, shape = 18, size = 1.95) +
  geom_errorbar(show.legend=FALSE,aes(xmin = mean - sd, xmax = mean + sd), width = 0.08,
                linewidth = 0.55, orientation = "y") +
  geom_segment(show.legend=FALSE,aes(x = mean, xend = mean,
                   y = as.numeric(direction) - 0.08,
                   yend = as.numeric(direction) + 0.08),
               linewidth = 0.95) +
  geom_text(show.legend=FALSE,aes(label = sprintf("%.1f", mean), x = mean + sd + mx * .032),
            hjust = 0, size = 2.25, colour = pal[["ink"]], fontface = "plain") +

  scale_colour_manual(values=c(Within=pal[["cgp"]], Across=pal[["gene"]],Random=pal[["neutral"]]),
   guide="none") +
  scale_y_continuous(breaks=dir_summary$direction,labels=ifelse(within,"Within batch",ifelse(dir_summary$contrast=="source","Across sources","Across batches")),limits=c(.5,max(centres)+.98),expand=c(0,0)) +
  scale_x_continuous(breaks=seq(0,mx,by=c(10,15,4,5)[j])) +
  coord_cartesian(xlim=c(0,mx),clip="off") +
  labs(title=letters[j],
       x=if(j%%2==1)"Top-1 hit rate (%)" else "Top-10 hit rate (%)",y=NULL) +
  theme(axis.text.y=element_text(size=6.4,margin=margin(l=42,r=2)))
 p_a
}
row_header=function(label) wrap_elements(full=grid::textGrob(label,
  gp=grid::gpar(fontfamily=font_family,fontsize=7,fontface="bold",col=pal[["ink"]])))
fig=wrap_plots(row_header("All matched queries"),make_panel(1),make_panel(2),
  row_header("Different well positions"),make_panel(3),make_panel(4),
  design="AA\nBC\nDD\nEF",
  heights=grid::unit(c(6,5,6,4),c("mm","null","mm","null"))) &
  theme(plot.title=element_text(size=8,face="bold",colour=pal[["ink"]]),legend.position="none",
        plot.background=element_rect(fill="white",colour=NA),
        plot.margin=margin(2,5,3,5))
save_pub <- function(plot, prefix, width_mm = 183, height_mm = 142, dpi = 600) {
  w <- width_mm / 25.4
  h <- height_mm / 25.4
  svglite::svglite(paste0(prefix, ".svg"), width = w, height = h, bg = "white")
  print(plot)
  invisible(dev.off())
  render_svg(prefix, c(x=dpi, x_preview=180))
  raster <- png::readPNG(paste0(prefix, ".png"))
  ragg::agg_tiff(paste0(prefix, ".tiff"), width=ncol(raster), height=nrow(raster),
                 units="px", res=dpi, compression="lzw", background="white")
  grid::grid.raster(raster, interpolate=FALSE)
  invisible(dev.off())
}

save_pub(fig,out_prefix,width_mm=183,height_mm=132,dpi=600)
