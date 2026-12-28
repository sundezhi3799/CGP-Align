read_csv <- function(file,show_col_types=FALSE,...) read.csv(file,check.names=FALSE,...)
write_csv <- function(x,file) write.csv(x,file,row.names=FALSE,na='')
all_args <- commandArgs(trailingOnly=FALSE)
script_path <- sub('^--file=', '', all_args[grepl('^--file=', all_args)][1])
base_dir <- dirname(normalizePath(script_path,winslash='/',mustWork=TRUE))
source(file.path(dirname(base_dir), "render.R"))
suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)

  library(grid)
  library(patchwork)
})

options(device=function(...) grDevices::cairo_pdf(file=tempfile(fileext=".pdf"),...))
source_dir <- file.path(base_dir,"source_data")
args <- commandArgs(trailingOnly=TRUE)
if(length(args)==0) args <- file.path(base_dir,"exports")
if(length(args)!=1) stop("Supply one output directory")
figure_dir <- args[1]
dir.create(figure_dir,recursive=TRUE,showWarnings=FALSE)
ink <- "#1F2D3A"
muted_ink <- "#5D6B78"
grid_col <- "#E9EEF3"
axis_col <- "#263542"
font_family <- "Arial"

source_levels <- c("DGIdb", "DrugRep", "Hetionet", "OpenBioLink", "PharMeBINet")
source_cols <- c(
  DGIdb = "#3F6A9A",
  DrugRep = "#5A8F35",
  Hetionet = "#B85A6A",
  OpenBioLink = "#8C5D9E",
  PharMeBINet = "#A9852E"
)
metric_cols <- c("AUPRC gain" = "#2A9D8F", "AUROC gain" = "#7E5AA6")
entity_cols <- c(Compound = "#2368A2", Gene = "#557F2C")
bg_cols <- c(Compound = "#7FB8DE", Gene = "#A8C86A")

theme_fig <- function(base_size = 7.6) {
  theme_classic(base_size = base_size, base_family = font_family) +
    theme(
      axis.line = element_line(linewidth = 0.28, colour = axis_col),
      axis.ticks = element_line(linewidth = 0.22, colour = axis_col),
      axis.text = element_text(size = base_size * 0.92, colour = muted_ink),
      axis.title = element_text(size = base_size * 1.02, colour = ink),
      legend.title = element_text(size = base_size * 0.90, colour = ink),
      legend.text = element_text(size = base_size * 0.86, colour = ink),
      panel.grid.major = element_line(linewidth = 0.16, colour = grid_col),
      panel.grid.minor = element_blank(),
      plot.tag = element_text(
        face = "bold",
        size = 8.5,
        family = font_family,
        colour = "black"
      ),
      plot.tag.position = c(0.005, 0.998),
      plot.margin = margin(3, 4, 3, 4)
    )
}

panel_tag <- function(label, x = -Inf, y = Inf, size = 4.4) {
  labs(tag = label)
}

fmt_k <- function(x) {
  ifelse(x >= 1000, paste0(format(round(x / 1000, 1), trim = TRUE), "k"), as.character(round(x)))
}

up_intersections <- read_csv(
  file.path(source_dir, "figure4a_relation_source_upset_intersections_main.csv"),
  show_col_types = FALSE
) %>%
  mutate(pattern_id = as.integer(pattern_id))
up_matrix <- read_csv(
  file.path(source_dir, "figure4a_relation_source_upset_matrix_main.csv"),
  show_col_types = FALSE
) %>%
  mutate(
    pattern_id = as.integer(pattern_id), active = tolower(active)=="true",
    name = factor(name, levels = rev(source_levels))
  )
up_sets <- read_csv(
  file.path(source_dir, "figure4a_relation_source_upset_set_sizes_main.csv"),
  show_col_types = FALSE
) %>%
  mutate(name = factor(name, levels = rev(source_levels)))

plot_a_top <- ggplot(up_intersections, aes(x = pattern_id, y = intersection_edges)) +
  geom_col(width = 0.62, fill = "#3F6A9A", alpha = 0.92) +
  geom_text(
    aes(label = fmt_k(intersection_edges)),
    vjust = -0.25,
    size = 2.35,
    family = font_family,
    colour = ink
  ) +
  panel_tag("a") +
  scale_x_continuous(breaks = up_intersections$pattern_id, expand = expansion(mult = c(0.03, 0.05))) +
  scale_y_continuous(
    expand = expansion(mult = c(0, 0.22)),
    labels = function(x) format(x, big.mark = ",", scientific = FALSE, trim = TRUE)
  ) +
  labs(x = NULL, y = "Edges") +
  theme_fig(7.1) +
  theme(
    axis.text.x = element_blank(),
    axis.ticks.x = element_blank(),
    panel.grid.major.x = element_blank(),
    plot.margin = margin(6, 3, 0, 4)
  )

plot_a_bottom <- ggplot(up_matrix, aes(x = pattern_id, y = name)) +
  geom_line(
    data = up_matrix %>% filter(active) %>% group_by(pattern_id) %>% filter(n() > 1),
    aes(group = pattern_id),
    linewidth = 0.34,
    colour = "#7C8B97"
  ) +
  geom_point(
    aes(fill = active),
    shape = 21,
    size = 2.05,
    stroke = 0.28,
    colour = "#60717D"
  ) +
  geom_text(
    data = up_sets,
    aes(x = 10.85, y = name, label = fmt_k(set_edges)),
    inherit.aes = FALSE,
    hjust = 0,
    size = 2.25,
    family = font_family,
    colour = muted_ink
  ) +
  scale_fill_manual(values = c("FALSE" = "#E4E9ED", "TRUE" = "#3F6A9A"), guide = "none") +
  scale_x_continuous(
    breaks = up_intersections$pattern_id,
    labels = paste0("I", up_intersections$pattern_id),
    expand = expansion(mult = c(0.03, 0.18))
  ) +
  labs(x = NULL, y = NULL) +
  coord_cartesian(clip = "off") +
  theme_fig(7.1) +
  theme(
    axis.text.x = element_text(size = 5.8, colour = muted_ink),
    axis.text.y = element_text(size = 6.4, colour = ink),
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    panel.grid = element_blank(),
    plot.margin = margin(0, 15, 3, 4)
  )

plot_a <- plot_a_top / plot_a_bottom + plot_layout(heights = c(0.58, 0.42))

lift_df <- read_csv(
  file.path(source_dir, "figure4b_target_transfer_lift50_main.csv"),
  show_col_types = FALSE
) %>%
  mutate(name = factor(name, levels = rev(source_levels)))

plot_b <- ggplot(lift_df, aes(y = name, x = mean_lift50)) +
  geom_vline(xintercept = 1, linewidth = 0.34, linetype = "dashed", colour = "#7C8B97") +
  geom_segment(aes(x = 1, xend = mean_lift50, yend = name), linewidth = 0.65, colour = "#2A9D8F", alpha = 0.92) +
  geom_point(size = 2.1, colour = "#138A7E") +
  geom_text(aes(label = sprintf("%.2f", mean_lift50)), hjust = -0.18, size = 2.45, family = font_family, colour = ink) +
  panel_tag("b") +
  scale_x_continuous(limits = c(0.85, max(lift_df$mean_lift50) + 0.7), breaks = c(1, 2, 3, 4), expand = expansion(mult = c(0.01, 0.08))) +
  labs(x = "Mean Lift@50", y = NULL) +
  theme_fig(7.3) +
  theme(panel.grid.major.y = element_blank(), plot.margin = margin(6, 4, 3, 5))

raw32 <- read_csv(file.path(source_dir,'relation_metrics32.csv'),show_col_types=FALSE)
keep <- c('RDKit','RDKit-Morgan','Morgan2048','AtomPair2048','Avalon1024','NYAN','ChemBERTa','MoLFormer','NYAN+RDKit','ChemBERTa+RDKit','MoLFormer+RDKit','CGP-Align_ESM2','CGP-Align+RDKit_ESM2','CGP-Align_aligned','CGP-Align+RDKit_aligned')
raw32 <- raw32 %>% filter(method %in% keep) %>% mutate(dimension=32)
all <- raw32
sm <- all %>% group_by(dimension,graph,source,method) %>% summarise(ap_sd=sd(auprc),auc_sd=sd(auroc),auprc=mean(auprc),auroc=mean(auroc),.groups='drop')
overall <- sm %>% group_by(dimension,graph,method) %>% summarise(auprc=mean(auprc),auroc=mean(auroc),.groups='drop')
order <- c('CGP-Align+RDKit_ESM2','CGP-Align_ESM2','MoLFormer+RDKit','ChemBERTa+RDKit','NYAN+RDKit','MoLFormer','ChemBERTa','NYAN','RDKit-Morgan','RDKit','Morgan2048','AtomPair2048','Avalon1024')
labels <- setNames(c('CGP-Align + RDKit','CGP-Align','MoLFormer + RDKit','ChemBERTa + RDKit','NYAN + RDKit','MoLFormer','ChemBERTa','NYAN','RDKit-Morgan','RDKit','Morgan','AtomPair','Avalon'),order)
src <- setNames(source_levels,tolower(source_levels))
bar_order <- c('RDKit','RDKit-Morgan','Morgan2048','AtomPair2048','Avalon1024',
 'NYAN','ChemBERTa','MoLFormer','CGP-Align_ESM2',
 'NYAN+RDKit','ChemBERTa+RDKit','MoLFormer+RDKit','CGP-Align+RDKit_ESM2')
bar_cols <- setNames(c('#9AA6B2','#B7936B','#D2B99D','#667883','#A5A777',
 '#128A7D','#9B83BF','#7353A2','#0B4C78','#78B8A9','#C4B1D5','#A697BF','#673C8F'),bar_order)
bc <- sm %>% filter(dimension==32,method %in% bar_order) %>%
 group_by(graph,source) %>% mutate(best=auprc==max(auprc)) %>% ungroup() %>%
 mutate(method=factor(method,levels=bar_order),source=factor(src[source],levels=source_levels),
 graph=factor(graph,levels=c('broad','strict'),labels=c('Broad relations','Target-related relations')))
stopifnot(nrow(bc)==130,all(is.finite(bc$ap_sd)),all(bc$ap_sd>=0))
bp <- position_dodge(width=.88)
plot_c <- ggplot(bc,aes(source,auprc,fill=method,group=method))+
 geom_col(position=bp,width=.84)+
 geom_errorbar(aes(ymin=auprc-ap_sd,ymax=auprc+ap_sd),position=bp,width=.22,linewidth=.18,colour='#39434B')+
 geom_point(aes(y=auprc+ap_sd+.025,alpha=best),position=bp,shape=25,size=1.1,fill='#17212E',colour='#17212E',stroke=.22,show.legend=FALSE)+
 scale_alpha_manual(values=c('TRUE'=1,'FALSE'=0),guide='none')+
 scale_fill_manual(values=bar_cols,breaks=bar_order,labels=labels[bar_order],drop=FALSE)+
 facet_grid(~graph)+
 scale_y_continuous(limits=c(0,.84),breaks=c(0,.2,.4,.6,.8),expand=c(0,0))+
 scale_x_discrete(expand=expansion(add=.5))+
 labs(x=NULL,y='AUPRC',fill=NULL,tag='c')+
 theme_fig(7.2)+theme(panel.grid.major.x=element_blank(),panel.grid.major.y=element_line(colour='#E6ECF2',linewidth=.15),
 axis.text.x=element_text(angle=20,hjust=1,size=6),axis.text.y=element_text(size=6),
 strip.background=element_blank(),strip.text=element_text(size=7.2,face='bold'),panel.spacing=unit(4,'mm'),
 legend.position='top',legend.text=element_text(size=6),legend.key.width=unit(3,'mm'),legend.key.height=unit(2,'mm'),
 legend.spacing.x=unit(2,'mm'),legend.margin=margin(0,0,3,0))+
 guides(fill=guide_legend(nrow=3,byrow=TRUE))

# Preserve the original data geometry; provide sufficient physical panel area.
plot_a_top <- plot_a_top + scale_x_continuous(limits=c(.5,11.9),breaks=1:10,expand=c(0,0))
plot_a_bottom <- plot_a_bottom + scale_x_continuous(limits=c(.5,11.9),breaks=1:10,labels=paste0('I',1:10),expand=c(0,0))
plot_a <- plot_a_top / plot_a_bottom + plot_layout(heights=c(.58,.42))
plot_c <- plot_c + facet_wrap(~graph,ncol=1) + theme(legend.margin=margin(0,0,2,0))
cold <- read_csv(file.path(source_dir,"metrics.csv"))
base <- raw32 %>% filter(method %in% order) %>% mutate(scenario='original')
combined <- bind_rows(base,cold)
stopifnot(nrow(combined)==1560,all(table(combined$scenario,combined$graph,combined$source,combined$method)==3))
rows <- combined %>% group_by(scenario,graph,method,seed) %>% summarise(ap=mean(auprc),.groups='drop') %>%
 group_by(scenario,graph,method) %>% summarise(value=mean(ap),sd=sd(ap),.groups='drop') %>%
 group_by(scenario,graph) %>% mutate(best=value==max(value)) %>% ungroup()
stopifnot(nrow(rows)==104,sum(rows$best)==8)
write_csv(rows,file.path(figure_dir,'overall_means.csv'))
# Source-specific absolute performance and descriptive within-source differences
sc <- c(compound='Cold compound',gene='Cold gene',unseen='Encoder-unseen compounds')
g <- c(broad='Broad relations',strict='Target-related relations')
ss <- combined %>% filter(scenario!='original') %>% group_by(scenario,graph,method,source) %>% summarise(ap=mean(auprc),sd=sd(auprc),.groups='drop')
stopifnot(nrow(ss)==390)
mm <- rows %>% filter(scenario!='original') %>% transmute(scenario,graph,method,ap=value,sd,source='mean')
stopifnot(max(abs(inner_join(mm,rows,by=c('scenario','graph','method')) %>% with(ap-value)))<1e-12)
dat <- bind_rows(ss,mm) %>% group_by(graph,scenario,source) %>% mutate(delta=ap-ap[method=='RDKit']) %>% ungroup() %>% mutate(graph=factor(graph,levels=names(g),labels=g),scenario=factor(scenario,levels=names(sc),labels=sc),y=7-match(source,c(names(src),'mean')))
write_csv(dat,file.path(figure_dir,'source_estimates.csv'))
main <- c('RDKit',order[2],order[1])
dots <- filter(dat,method %in% main) %>% mutate(yy=y+c(.29,0,-.29)[match(method,main)])
dots <- dots %>% mutate(lo=ap-sd,hi=ap+sd)
stopifnot(nrow(dots)==108,min(dots$lo)>.48,max(dots$hi)<.75)
write_csv(dots,file.path(figure_dir,'panel_d.csv'))
fac <- facet_grid(graph~scenario)
style <- theme_fig(7.2)+theme(strip.background=element_blank(),strip.text=element_text(face='bold',size=7.1,colour=ink),strip.text.y=element_text(size=6.1,margin=margin(0,1,0,1)),panel.grid.major.y=element_blank(),panel.grid.major.x=element_line(colour=grid_col,linewidth=.2),axis.line.y=element_blank(),axis.ticks.y=element_blank(),axis.text.y=element_text(size=6.6,colour=ink),legend.position='top',legend.margin=margin(0,0,1,0),legend.text=element_text(size=6.7),legend.key.height=unit(3,'mm'),panel.spacing=unit(3,'mm'),plot.margin=margin(6,4,3,4))
plot_d <- ggplot(dots)+fac+
 annotate('rect',xmin=-Inf,xmax=Inf,ymin=.5,ymax=1.5,fill='#EDF2F5')+
 geom_hline(yintercept=seq(1.5,5.5,1),colour='#F1F4F7',linewidth=.14)+
 geom_errorbar(aes(xmin=lo,xmax=hi,y=yy,colour=method),orientation='y',width=.23,linewidth=.28,show.legend=FALSE)+
 geom_point(aes(x=ap,y=yy,colour=method,shape=method),size=.91,stroke=.19)+
 scale_colour_manual(NULL,values=bar_cols[main],breaks=main,labels=labels[main])+
 scale_shape_manual(NULL,values=setNames(c(15,17,16),main),breaks=main,labels=labels[main])+
 scale_y_continuous(NULL,breaks=6:1,labels=c(source_levels,'Mean'),limits=c(.5,6.5),expand=c(0,0))+
 scale_x_continuous('AUPRC',breaks=seq(.5,.75,.05),limits=c(.48,.76),expand=c(0,0))+
 labs(tag='d')+style+theme(axis.text.y=element_text(size=7),axis.text.x=element_text(size=6.8),legend.text=element_text(size=7),legend.key.width=unit(4,'mm'))+guides(shape=guide_legend(override.aes=list(size=1.55)))
separate <- function(p){
 t <- ggplotGrob(p)
 cols <- sort(unique(t$layout$l[grepl('^panel-',t$layout$name)]))
 stopifnot(length(cols)==3)
 j <- cols[3]-1
 t$widths[j] <- unit(7,'mm')
 panels <- t$layout[grepl('^panel-|^strip-t',t$layout$name),]
 gtable::gtable_add_grob(t,segmentsGrob(.5,0,.5,1,gp=gpar(col='#BCC8D0',lwd=.8)),t=min(panels$t),b=max(panels$b),l=j)
}
figure4 <- ((plot_a|plot_b)+plot_layout(widths=c(1.1,1))) / plot_c / wrap_elements(full=separate(plot_d)) + plot_layout(heights=c(49,63,88))
detail <- filter(dat,method!='RDKit') %>% mutate(method=factor(method,levels=rev(setdiff(order,'RDKit'))),yy=as.numeric(method)+(ifelse(source=='mean',0,c(-3,-2,-1,1,2)[match(source,names(src))]))*.148)
plot_detail <- ggplot(detail)+fac+
 geom_hline(yintercept=seq(1.5,11.5,1),colour='#E9EFF4',linewidth=.2)+
 geom_vline(xintercept=0,colour='#62707A',linewidth=.35,linetype=2)+
 geom_point(data=filter(detail,source!='mean'),aes(delta,yy,colour=source),size=.92)+
 geom_point(data=filter(detail,source=='mean'),aes(delta,yy,colour=source),shape=18,size=1.47)+
 scale_colour_manual(NULL,values=c(setNames(source_cols,names(src)),mean='#13232D'),breaks=c(names(src),'mean'),labels=c(source_levels,'Mean'),guide=guide_legend(nrow=1,override.aes=list(shape=c(rep(16,5),18),size=c(rep(1.6,5),2.3))))+
 scale_x_continuous('\u0394AUPRC relative to RDKit',breaks=seq(-.08,.08,.02))+
 scale_y_continuous(NULL,breaks=1:12,labels=labels[levels(detail$method)],expand=expansion(add=.58))+style+theme(axis.text.x=element_text(size=6))

export <- function(p,name,h){
 prefix <- file.path(figure_dir,name)
 svglite::svglite(paste0(prefix,'.svg'),width=183/25.4,height=h/25.4,bg='white')
 print(p);invisible(dev.off())
 render_svg(prefix, c(x=600, x_preview=180, x_word=120))
 raster <- png::readPNG(paste0(prefix,'.png'))
 ragg::agg_tiff(paste0(prefix,'.tiff'),width=ncol(raster),height=nrow(raster),units='px',res=600,compression='lzw',background='white')
 grid::grid.raster(raster,interpolate=FALSE);invisible(dev.off())
}
export(figure4,'Figure_4',200)

export(wrap_elements(full=separate(plot_detail)),'Supplementary_Figure_S8',210)
