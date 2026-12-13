#!/usr/bin/env Rscript
# Run only after reviewing analysis/outcomes.csv and missingness diagnostics.
# Install lme4 and emmeans in your R environment before using this script.
args <- commandArgs(trailingOnly=TRUE)
if (!(length(args) %in% 2:3)) stop("Usage: Rscript scripts/fit_model.R outcomes.csv output_directory [drop,terms]")
# Optional third argument: comma-separated random intercepts to drop (e.g. query_id) when a
# planned fit is singular because that variance is estimated at zero. Record it in the report.
drop <- if (length(args) == 3) strsplit(args[3], ",")[[1]] else character(0)
groups <- setdiff(c("query_id", "paper_id", "unit_id", "target_unit_id"), drop)
if (length(setdiff(drop, c("query_id", "paper_id", "unit_id", "target_unit_id")))) stop("Unknown term to drop")
library(lme4)
library(emmeans)
d <- read.csv(args[1], na.strings=c("", "NA"))
dir.create(args[2], recursive=TRUE, showWarnings=FALSE)
d <- subset(d, status == "ok" & !is.na(cited))
if (!nrow(d)) stop("No completed scientific experiment outcomes")
for (setup_name in unique(d$setup)) {
  s <- droplevels(subset(d, setup == setup_name))
  s$condition <- relevel(factor(s$condition), ref="original")
  if (length(unique(s$query_id)) < 5) stop("Too few query clusters to fit planned model")
  # Extra intercepts account for multiple source trajectories per query and
  # multiple target papers per frozen session. Inspect singularity before use.
  form <- as.formula(paste("cited ~ condition +", paste0("(1|", groups, ")", collapse=" + ")))
  model <- glmer(form, data=s, family=binomial(), control=glmerControl(optimizer="bobyqa"))
  saveRDS(model, file.path(args[2], paste0(setup_name, "_model.rds")))
  capture.output(summary(model), file=file.path(args[2], paste0(setup_name, "_model.txt")))
  write.csv(as.data.frame(confint(model, parm="beta_", method="Wald")),
            file.path(args[2], paste0(setup_name, "_coefficient_ci.csv")))
  estimates <- emmeans(model, ~condition)
  write.csv(as.data.frame(summary(contrast(estimates, "trt.vs.ctrl", ref=1),
                                  infer=TRUE, adjust="holm")),
            file.path(args[2], paste0(setup_name, "_vs_original.csv")), row.names=FALSE)
  pairs <- list(c("metadata_high", "metadata_low"))
  contrasts <- list()
  levels <- levels(s$condition)
  for (pair in pairs) {
    if (all(pair %in% levels)) {
      v <- rep(0, length(levels)); v[match(pair, levels)] <- c(1, -1)
      contrasts[[paste(pair, collapse="_vs_")]] <- v
    }
  }
  if (length(contrasts)) write.csv(as.data.frame(summary(contrast(estimates, contrasts),
                                                        infer=TRUE, adjust="holm")),
                                  file.path(args[2], paste0(setup_name, "_planned_contrasts.csv")), row.names=FALSE)
  if (isSingular(model)) warning(setup_name, ": singular fit; review random-effects design before reporting")
}
