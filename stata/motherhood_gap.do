/*==============================================================================
  The motherhood employment gap in Italy
  Istat Labour Force Survey (RCFL), public-use file (mIcro.STAT), Q4 2024
  ------------------------------------------------------------------------------
  Author : Giulia Testa
  Data   : data/RCFL_Microdati_2024_Quarto_trimestre.txt (see data/README.md)
  Run    : open Stata in the repository root, then   do stata/motherhood_gap.do
  Output : output/stata_log.txt and PNG charts in output/stata_figures/

  Research question
    How much does having young children reduce women's employment and working
    hours in Italy, and is there any comparable effect for men?

  Steps
    1. Import the microdata and keep the variables we need
    2. Build household-level child counts and the analysis sample
    3. Descriptive statistics
    4. Extensive margin: employment (linear probability model + probit AMEs)
    5. Heterogeneity by education and macro-area
    6. Intensive margin: part-time and weekly hours (+ Heckman correction)

  All estimates use the survey's grossing-up weights (pweights) and standard
  errors clustered by household, except the Heckman two-step, which Stata only
  allows unweighted. python/analysis.py reproduces every number.
==============================================================================*/

version 16
clear all
set more off

* If Stata was started inside the stata/ folder (e.g. by double-clicking this
* do-file), move up to the repository root so the relative paths work.
local here = subinstr("`c(pwd)'", char(92), "/", .)
if substr("`here'", -6, .) == "/stata" {
    quietly cd ..
}
set linesize 140

capture mkdir "output"
capture mkdir "output/stata_figures"
capture log close
log using "output/stata_log.txt", text replace


/*------------------------------------------------------------------------------
  1. IMPORT
------------------------------------------------------------------------------*/

import delimited "data/RCFL_Microdati_2024_Quarto_trimestre.txt", ///
    delimiter(tab) varnames(1) case(preserve) clear

keep MCRFAM SESSO CLETAS RELPARM STACIM COND3 PIEPAR QC32MCR QC28 QC29 ///
     HATLEV3MOD CITTAD RIP3 REGMCR COEF_CCP

* Empty fields (questions not asked) are read as blanks: convert everything to numbers
destring _all, replace force

* 427 people living outside private households have no household code
drop if missing(MCRFAM)

* Grossing-up weight: stored with one implied decimal
gen double w = COEF_CCP / 10
label var w "Survey weight"

label var SESSO    "Sex (1 male, 2 female)"
label var CLETAS   "Age class (17 classes)"
label var RELPARM  "Relationship to the household reference person"
label var COND3    "Labour status (1 employed, 2 unemployed, 3 inactive)"
label var PIEPAR   "Full-time (1) / part-time (2)"
label var QC32MCR  "Usual weekly hours, in classes"
label var HATLEV3MOD "Education: 1 lower sec. or less, 2 upper sec., 3 tertiary"
label var RIP3     "Macro-area: 1 North, 2 Centre, 3 South and islands"
label var REGMCR   "Region"


/*------------------------------------------------------------------------------
  2. HOUSEHOLD CHILD COUNTS AND ANALYSIS SAMPLE
------------------------------------------------------------------------------*/

* Children = sons and daughters of the reference person (PR) or of the PR's partner
* (RELPARM 6 and 7). CLETAS: 1 = 0-2, 2 = 3-5, 3 = 6-10, 4 = 11-14, 5+ = 15 or older
gen byte child = inlist(RELPARM, 6, 7)

bysort MCRFAM: egen k02  = total(child & CLETAS == 1)
bysort MCRFAM: egen k35  = total(child & CLETAS == 2)
bysort MCRFAM: egen k614 = total(child & inrange(CLETAS, 3, 4))
bysort MCRFAM: egen k15p = total(child & CLETAS >= 5 & !missing(CLETAS))
bysort MCRFAM: egen gp_n = total(inlist(RELPARM, 4, 5))         // parent or parent-in-law of PR
bysort MCRFAM: egen partner_n = total(inlist(RELPARM, 2, 3))    // spouse or cohabiting partner of PR

* Sample: adults aged 25-49 (CLETAS 7-11) who are the PR or the PR's spouse/partner,
* so that the children counted above are their own
keep if inrange(CLETAS, 7, 11) & inlist(RELPARM, 1, 2, 3)

gen byte female   = SESSO == 2
gen byte employed = COND3 == 1
label var female   "Woman"
label var employed "Employed"

gen kids_u15 = k02 + k35 + k614
gen byte youngest = 0
replace  youngest = 3 if k614 > 0
replace  youngest = 2 if k35  > 0
replace  youngest = 1 if k02  > 0
label define youngest 0 "No child under 15" 1 "Youngest 0-2" 2 "Youngest 3-5" 3 "Youngest 6-14"
label values youngest youngest
label var youngest "Age of youngest child"

gen byte nkids = min(kids_u15, 3)
gen byte two_kids        = nkids == 2
gen byte three_plus_kids = nkids == 3
label var two_kids        "Two children under 15 (vs one)"
label var three_plus_kids "Three or more children under 15 (vs one)"

gen byte older_kids  = k15p > 0
gen byte grandparent = gp_n > 0
gen byte partner     = inlist(RELPARM, 2, 3) | partner_n > 0
gen byte married     = STACIM == 2
gen byte foreign     = CITTAD > 1 & !missing(CITTAD)
gen byte educ        = HATLEV3MOD
gen byte tertiary    = educ == 3
gen byte south       = RIP3 == 3
gen byte under6      = inlist(youngest, 1, 2)
label var older_kids  "Child aged 15+ at home"
label var grandparent "Grandparent lives in the household"
label var partner     "Lives with a partner"
label var married     "Married"
label var foreign     "Foreign citizen"
label var under6      "Youngest child under 6"

* Intensive-margin outcomes (employed only)
gen byte parttime = PIEPAR == 2 if employed == 1
gen byte pt_care  = (QC29 == 3) if parttime == 1     // part-time to care for children/relatives
gen hours = .
replace hours = 2.5  if QC32MCR == 1
replace hours = 8    if QC32MCR == 2
replace hours = 15.5 if QC32MCR == 3
replace hours = 25.5 if QC32MCR == 4
replace hours = 35.5 if QC32MCR == 5
replace hours = 45.5 if QC32MCR == 6
replace hours = 55.5 if QC32MCR == 7
replace hours = 65   if QC32MCR == 8      // class 9 = not available -> missing
label var parttime "Works part-time"
label var hours    "Usual weekly hours (class mid-point)"

count                       // 22,860 adults
count if female == 1        // 12,230 women
codebook MCRFAM, compact    // 15,907 households

* Controls used in every model
global kids     "i.youngest two_kids three_plus_kids"
global controls "older_kids partner married foreign i.CLETAS i.educ i.REGMCR"


/*------------------------------------------------------------------------------
  3. DESCRIPTIVE STATISTICS
------------------------------------------------------------------------------*/

* Sample profile by sex (weighted means)
tabstat employed tertiary partner south foreign [aw = w], by(female) statistics(mean) format(%5.3f)

* Employment rate by age of youngest child: women vs men
tabstat employed [aw = w] if female == 1, by(youngest) statistics(mean n) format(%5.3f)
tabstat employed [aw = w] if female == 0, by(youngest) statistics(mean n) format(%5.3f)

* Employment rate by number of children under 15
tabstat employed [aw = w] if female == 1, by(nkids) statistics(mean n) format(%5.3f)
tabstat employed [aw = w] if female == 0, by(nkids) statistics(mean n) format(%5.3f)

* Part-time share among the employed
tabstat parttime [aw = w] if female == 1, by(youngest) statistics(mean n) format(%5.3f)
tabstat parttime [aw = w] if female == 0, by(youngest) statistics(mean n) format(%5.3f)

* Why women work part-time: care (QC29 = 3) and involuntary part-time (QC28 = 2)
tabstat pt_care [aw = w] if female == 1 & parttime == 1, statistics(mean n)
gen byte pt_invol = (QC28 == 2) if parttime == 1
tabstat pt_invol [aw = w] if female == 1 & parttime == 1, statistics(mean n)

label define female 0 "Men" 1 "Women"
label values female female
graph bar (mean) employed [pw = w], over(female) over(youngest, ///
    relabel(1 "No child <15" 2 "Youngest 0-2" 3 "Youngest 3-5" 4 "Youngest 6-14")) ///
    asyvars ytitle("Employment rate") ylabel(0(.2)1) ///
    title("Employment rate of adults aged 25-49") name(emp_bar, replace)
graph export "output/stata_figures/employment_by_youngest.png", replace width(1600)


/*------------------------------------------------------------------------------
  4. EXTENSIVE MARGIN: EMPLOYMENT
------------------------------------------------------------------------------*/

* Linear probability model, women and men separately.
* The grandparent dummy is included here and excluded from the hours equation (section 6).
regress employed $kids grandparent $controls if female == 1 [pw = w], vce(cluster MCRFAM)
estimates store lpm_women
regress employed $kids grandparent $controls if female == 0 [pw = w], vce(cluster MCRFAM)
estimates store lpm_men

estimates table lpm_women lpm_men, ///
    keep(1.youngest 2.youngest 3.youngest two_kids three_plus_kids older_kids partner married ///
         grandparent foreign 2.educ 3.educ) b(%9.4f) se(%9.4f) p(%9.4f) stats(N r2)

* Is the effect of a child aged 0-2 different for women and men?
* (pooled model fully interacted with sex)
regress employed i.female##($kids grandparent older_kids partner married foreign i.CLETAS i.educ i.REGMCR) ///
    [pw = w], vce(cluster MCRFAM)
test 1.female#1.youngest

* Probit with average marginal effects (women): robustness check on the LPM
probit employed i.youngest i.two_kids i.three_plus_kids grandparent $controls ///
    if female == 1 [pw = w], vce(cluster MCRFAM)
margins, dydx(i.youngest i.two_kids i.three_plus_kids)


/*------------------------------------------------------------------------------
  5. HETEROGENEITY (WOMEN): EDUCATION AND MACRO-AREA
------------------------------------------------------------------------------*/

gen byte under6_x_tertiary = under6 * tertiary
gen byte under6_x_south    = under6 * south
label var under6_x_tertiary "Child under 6 x tertiary education"
label var under6_x_south    "Child under 6 x South"

regress employed $kids grandparent under6_x_tertiary under6_x_south $controls ///
    if female == 1 [pw = w], vce(cluster MCRFAM)

* Raw employment rates behind Figure 3 of the report
gen byte area = south
label define area 0 "Centre-North" 1 "South"
label values area area
forvalues a = 0/1 {
    display _n as text "Area: " as result cond(`a' == 0, "Centre-North", "South")
    display as text "  without a child under 6:"
    tabstat employed [aw = w] if female == 1 & area == `a' & under6 == 0, by(educ) statistics(mean n) format(%5.3f)
    display as text "  with a child under 6:"
    tabstat employed [aw = w] if female == 1 & area == `a' & under6 == 1, by(educ) statistics(mean n) format(%5.3f)
}


/*------------------------------------------------------------------------------
  6. INTENSIVE MARGIN (EMPLOYED WOMEN): PART-TIME AND HOURS
------------------------------------------------------------------------------*/

* Probability of working part-time
regress parttime $kids $controls if female == 1 & employed == 1 [pw = w], vce(cluster MCRFAM)
estimates store pt_women

* Usual weekly hours (class mid-points; 301 workers with hours not available are dropped)
regress hours $kids $controls if female == 1 & employed == 1 [pw = w], vce(cluster MCRFAM)
estimates store hours_women

estimates table pt_women hours_women, ///
    keep(1.youngest 2.youngest 3.youngest two_kids three_plus_kids) b(%9.4f) se(%9.4f) p(%9.4f) stats(N r2)

* Heckman two-step: hours are only observed for women who work, and the women who
* work may differ from those who do not. Exclusion restriction: a grandparent in the
* household (can help with childcare, so affects the decision to work, assumed not to
* affect hours once working). It is a weak instrument, so this is a robustness check.
heckman hours $kids $controls ///
    if female == 1 & !(employed == 1 & missing(hours)), ///
    select(employed = $kids grandparent $controls) twostep


log close
