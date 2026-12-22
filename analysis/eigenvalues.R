# Written with the assistance of ChatGPT 6.3 Astra.

library(dplyr)
library(readr)
library(lme4)
library(lmerTest)
library(emmeans)

# Load data
df <- read_csv("./Results/Landscape/SensorSpace/evals_LongFormat_ANOVA_short_2to30.csv") %>%
  mutate(
    Subject   = factor(Subject),
    Timepoint = factor(Timepoint, levels = c("V2", "V3", "V4")),
    Frequency = factor(Frequency)
  )

# Preserve the original sum coding for the visit factor.
options(contrasts = c("contr.sum", "contr.poly"))

# Use the same participant random intercept at each frequency.
fit_one_freq <- function(d) {
  model <- lmer(Value ~ Timepoint + (1 | Subject), data = d, REML = FALSE)
  means <- emmeans(model, ~ Timepoint)
  planned <- contrast(means, list("V3 - V2" = c(-1, 1, 0),
                                  "V4 - V2" = c(-1, 0, 1)), adjust = "none")
  as.data.frame(planned) %>% mutate(Frequency = as.character(unique(d$Frequency)))
}

# Run across frequencies
planned_all <- df %>%
  group_by(Frequency) %>%
  group_map(~ fit_one_freq(.x), .keep = TRUE) %>%
  bind_rows() %>%
  arrange(as.numeric(Frequency), contrast)

# Preserve the archived within-contrast correction, and explicitly report
# the pooled 29 frequency × 2 visit correction described in the main text.
stopifnot(nrow(planned_all)==58)
planned_all <- planned_all %>%
  group_by(contrast) %>%
  mutate(p_fdr_across_freq = p.adjust(p.value,"BH")) %>%
  ungroup() %>%
  mutate(p_fdr_58 = p.adjust(p.value,"BH"))
dir.create("output",showWarnings=FALSE)
write_csv(planned_all,"output/eigenvalues.csv")
