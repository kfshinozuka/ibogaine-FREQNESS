# Figures 3, 5 and S8. See README.md for keyed input schemas.
# Written with the assistance of ChatGPT Astra 6.3.
suppressPackageStartupMessages({
  library(lmerTest)
  library(emmeans)
})
args <- commandArgs(trailingOnly=TRUE)
out <- args[3]
save_table <- function(x, name) write.csv(x, file.path(out,name), row.names=FALSE)
coef_table <- function(fit, terms) {
  # lmerTest supplies an estimate, SE, Satterthwaite degrees of freedom, t and p for
  # each term. Construct a pointwise 95% interval using that term’s own degrees of
  # freedom.
  x <- coef(summary(fit))[terms,,drop=FALSE]
  width <- qt(.975,x[,3])*x[,2]
  data.frame(term=terms,b=x[,1],se=x[,2],df=x[,3],t=x[,4],p=x[,5],
             low=x[,1]-width,high=x[,1]+width)
}
if (args[1]=="clinical") {
  d <- read.csv(args[2],colClasses=c(id="character"),na.strings=c("","NA"))
  # Input values are raw baseline minus follow-up scores. Positive improvement
  # therefore means fewer symptoms. The order sets intrusion as the reference domain.
  domains <- c("intrusion","avoidance","cognition","arousal")
  stopifnot(!anyNA(d), !anyDuplicated(d[c("id","visit")]),
            all(d$visit %in% c("immediate","month")), all(is.finite(d$shift)))
  d$id <- factor(d$id)
  # Stack four domain observations per participant and visit. They share the same EEG
  # shift at that visit. No averaging over time or z-scoring occurs here.
  long <- do.call(rbind,lapply(domains,function(s)
    data.frame(id=d$id,visit=d$visit,shift=d$shift,subscale=s,improvement=d[[s]])))
  long$subscale <- factor(long$subscale,levels=domains)
  # A participant intercept captures dependence among repeated scores. varIdent
  # permits different residual spreads because the four CAPS-5 domains have different
  # ranges. Visit is absent as a predictor, so the slope for a given domain is shared
  # across visits.
  fit <- nlme::lme(improvement ~ shift*subscale, random=~1|id,
    weights=nlme::varIdent(form=~1|subscale),data=long,method="REML",
    control=nlme::lmeControl(opt="optim",maxIter=500,msMaxIter=500))
  # For intrusion, the slope is the shift coefficient. Each other slope adds its
  # interaction coefficient to that reference slope. emtrends propagates their
  # covariance into the SE.
  slopes <- emtrends(fit,~subscale,var="shift")
  tests <- as.data.frame(summary(slopes,infer=c(TRUE,TRUE)))
  tests$p_FDR <- p.adjust(tests$p.value,"BH")
  save_table(tests,"slopes.csv")
  # The joint null sets all four slopes to zero. The interaction row in the marginal
  # ANOVA below instead tests whether the four slopes are equal, allowing a common
  # nonzero slope.
  save_table(as.data.frame(test(slopes,joint=TRUE)),"joint.csv")
  a <- as.data.frame(anova(fit,type="marginal"))
  save_table(data.frame(term=rownames(a),a),"interaction.csv")
  # Return to one row per participant and visit. Summing the four complete domain
  # improvements gives total improvement. Its model is separate from the BH family of
  # four domain slopes.
  d$total <- rowSums(d[domains])
  total <- lmer(total ~ shift + (1|id), data=d,REML=TRUE,
                control=lmerControl(optimizer="bobyqa",optCtrl=list(maxfun=200000)))
  save_table(coef_table(total,"shift"),"total.csv")
} else if (args[1]=="gains") {
  d <- read.csv(args[2],colClasses=c(id="character"))
  # Baseline is the reference level. Each follow-up coefficient therefore estimates
  # change from baseline in the fitted gain’s original units.
  d$visit <- factor(d$visit,levels=c("baseline","immediate","month"))
  stopifnot(!anyNA(d),!anyDuplicated(d[c("id","visit")]))
  # Fit each gain separately so each has its own intercept variance and residual
  # variance. The participant intercept links repeated visits within a fit.
  results <- do.call(rbind,lapply(c("x","y","z"),function(key){
    d$gain <- d[[key]]
    fit <- lmer(gain ~ visit + (1|id), data=d, REML=TRUE)
    data.frame(parameter=key,coef_table(fit,c("visitimmediate","visitmonth")))
  }))
  # Combine both follow-ups for all three parameters into one family of six two-sided
  # tests.
  results$p_FDR <- p.adjust(results$p,"BH")
  save_table(results,"gains.csv")
} else stop("Unknown analysis")
