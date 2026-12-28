render_svg <- function(prefix, dpi) {
  svg <- paste0(prefix, '.svg')
  converter <- Sys.getenv("RSVG_CONVERT", Sys.which("rsvg-convert"))
  if (nzchar(converter)) {
    convert <- function(fmt, path, extra=character()) {
      args <- c(paste0("--format=",fmt), "--output",shQuote(path),extra,shQuote(svg))
      status <- system2(converter,args,env=if (.Platform$OS.type == 'unix') 'LD_LIBRARY_PATH=' else character())
      if (status != 0) stop("Failed to render ", svg)
    }
    convert("pdf",paste0(prefix,'.pdf'))
    for (suffix in names(dpi)) {
      convert("png",paste0(prefix,substring(suffix,2),'.png'),c("--dpi-x",dpi[[suffix]],"--dpi-y",dpi[[suffix]]))
    }
    return(invisible(NULL))
  }
  rsvg::rsvg_pdf(svg, paste0(prefix, '.pdf'))
  header <- readLines(svg, n=3, warn=FALSE)
  width <- as.numeric(sub(".*width=['\"]([0-9.]+)pt.*", "\\1", grep('<svg ',header,value=TRUE)[1]))
  stopifnot(is.finite(width))
  for (suffix in names(dpi)) {
    rsvg::rsvg_png(svg, paste0(prefix, substring(suffix, 2), '.png'),
                   width=round(width * dpi[[suffix]] / 72))
  }
}
