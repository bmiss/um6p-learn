"""Parameterised practice problems with exact, computed solutions.

Every call draws a new business scenario and new numbers, so students can
practise as often as they like. Solutions are computed here (SciPy), never
written by a language model, so the MIT tutor always checks students against
a correct answer.

Levels
  1 Foundation: one or two direct computations, fully scaffolded.
  2 Core: multi-step problem with interpretation.
  3 Advanced: less scaffolding, a twist and a business decision.

A problem is fully determined by (competency, level, seed): the same triple
always gives the same problem, which keeps sessions reproducible.
"""
import math
import random

from scipy import stats

LEVELS = {1: "Foundation", 2: "Core", 3: "Advanced"}


# --- helpers ----------------------------------------------------------------

def r(x, d=4):
    """Round for display; avoids '-0.0'."""
    v = round(float(x), d)
    return 0.0 if v == 0 else v


def pct(x, d=1):
    return f"{r(100 * x, d)}%"


def nums(values):
    return ", ".join(str(v) for v in values)


def pval_text(p):
    return "< 0.0001" if p < 1e-4 else f"{r(p, 4)}"


def decision(p, alpha=0.05):
    return (f"p {'<' if p < alpha else '>='} {alpha}: "
            + ("reject H0" if p < alpha else "do not reject H0"))


def sample_sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


REJECT = ["Reject H0", "Do not reject H0"]
MODELS3 = ["Model 1", "Model 2", "Model 3"]


def N(label, value, tol=None):
    """Numeric final answer. Default tolerance: 1% or 0.002."""
    value = float(value)
    if tol is None:
        tol = max(0.01 * abs(value), 0.002)
    return {"label": label, "type": "number", "value": value, "tol": tol}


def C(label, options, answer):
    """Multiple-choice final answer (index into options)."""
    return {"label": label, "type": "choice", "options": list(options),
            "answer": int(answer)}


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


# --- 1. descriptive statistics ------------------------------------------------

DESC_CONTEXTS = [
    ("daily sales of a Casablanca bakery", "thousand MAD", 12, 3),
    ("delivery times of an e-commerce courier", "hours", 30, 6),
    ("monthly spending of loyalty-card customers", "hundred MAD", 45, 9),
    ("call-centre handling times", "minutes", 8, 2),
]


def gen_descriptive(rng, level):
    what, unit, centre, spread = rng.choice(DESC_CONTEXTS)
    if level == 1:
        xs = [max(1, round(rng.gauss(centre, spread))) for _ in range(6)]
        m, md, s = sum(xs) / 6, median(xs), sample_sd(xs)
        statement = (f"A manager records 6 observations of the {what} ({unit}): "
                     f"{nums(xs)}.\n(a) Compute the mean.\n(b) Compute the "
                     f"median.\n(c) Compute the sample standard deviation.")
        solution = (f"(a) Mean = {sum(xs)}/6 = {r(m, 3)}.\n(b) Sorted: "
                    f"{nums(sorted(xs))}; median = {r(md, 3)}.\n(c) Sample "
                    f"variance = sum of squared deviations/(n-1) = "
                    f"{r(s ** 2, 3)}; s = {r(s, 3)} {unit}.")
        return (f"Summarising {what}", statement, solution,
                [N("Mean", m), N("Median", md),
                 N("Sample standard deviation", s)])
    if level == 2:
        xs = [max(1, round(rng.gauss(centre, spread))) for _ in range(7)]
        outlier = round(centre + rng.uniform(4, 6) * spread)
        xs.append(outlier)
        rng.shuffle(xs)
        m, md, s = sum(xs) / 8, median(xs), sample_sd(xs)
        statement = (f"Eight observations of the {what} ({unit}): "
                     f"{nums(xs)}.\n(a) Compute the mean, median and sample "
                     f"standard deviation.\n(b) Compute the coefficient of "
                     f"variation.\n(c) Which measure of centre better "
                     f"describes a typical value here, and why?")
        solution = (f"(a) Mean = {r(m, 3)}, median = {r(md, 3)}, s = "
                    f"{r(s, 3)}.\n(b) CV = s/mean = {pct(s / m)}.\n(c) The "
                    f"value {outlier} is an outlier that pulls the mean "
                    f"above the median; the median ({r(md, 3)}) is the more "
                    f"robust description of a typical value.")
        return (f"Outliers in {what}", statement, solution,
                [N("Mean", m), N("Median", md),
                 N("Sample standard deviation", s),
                 N("Coefficient of variation (decimal, e.g. 0.25)", s / m),
                 C("Better measure of a typical value", ["Mean", "Median"],
                   1)])
    a = [max(1, round(rng.gauss(centre, spread))) for _ in range(7)]
    b = [max(1, round(rng.gauss(centre * 1.3, spread * 1.1)))
         for _ in range(7)]
    ma, sa, mb, sb = sum(a) / 7, sample_sd(a), sum(b) / 7, sample_sd(b)
    new = round(ma + rng.choice([-1, 1]) * rng.uniform(1.5, 2.5) * sa)
    z = (new - ma) / sa
    cva, cvb = sa / ma, sb / mb
    steadier = "A" if cva < cvb else "B"
    statement = (f"Two branches report the {what} ({unit}).\nBranch A: "
                 f"{nums(a)}\nBranch B: {nums(b)}\nManagement wants to know "
                 f"which branch is more consistent *relative to its usual "
                 f"level*, and whether a new value of {new} at branch A is "
                 f"unusual. Analyse and recommend.")
    solution = (f"Branch A: mean {r(ma, 3)}, s {r(sa, 3)}, CV {pct(cva)}.\n"
                f"Branch B: mean {r(mb, 3)}, s {r(sb, 3)}, CV {pct(cvb)}.\n"
                f"Relative consistency is compared with the CV (the means "
                f"differ), so branch {steadier} is more consistent.\nz-score "
                f"of {new} at A = ({new} - {r(ma, 3)})/{r(sa, 3)} = "
                f"{r(z, 2)}; |z| {'>' if abs(z) > 2 else '<='} 2, so it is "
                f"{'unusual' if abs(z) > 2 else 'not unusual'} by the usual "
                f"two-standard-deviation rule.")
    return (f"Comparing branches: {what}", statement, solution,
            [N("CV of branch A (decimal)", cva),
             N("CV of branch B (decimal)", cvb),
             C("More consistent branch", ["A", "B"],
               0 if steadier == "A" else 1),
             N(f"z-score of {new} at branch A", z),
             C(f"Is {new} unusual at branch A?", ["Yes", "No"],
               0 if abs(z) > 2 else 1)])


# --- 2. probability -------------------------------------------------------

PROB_CONTEXTS = [
    ("buys a smartphone", "buys a protection plan", "an electronics store"),
    ("opens the newsletter", "makes a purchase", "an online retailer"),
    ("has a savings account", "has a credit card", "a bank"),
]


def gen_probability(rng, level):
    ea, eb, firm = rng.choice(PROB_CONTEXTS)
    if level == 1:
        pa, pb = r(rng.uniform(.3, .6), 2), r(rng.uniform(.2, .5), 2)
        pab = r(rng.uniform(.05, min(pa, pb) - .03), 2)
        union, cond = pa + pb - pab, pab / pb
        statement = (f"At {firm}, P(customer {ea}) = {pa}, P(customer "
                     f"{eb}) = {pb} and P(both) = {pab}.\n(a) Find the "
                     f"probability that a customer does at least one of the "
                     f"two.\n(b) Find P({ea} | {eb}).\n(c) Are the two "
                     f"events independent?")
        solution = (f"(a) P(A or B) = {pa} + {pb} - {pab} = {r(union)}.\n"
                    f"(b) P(A|B) = {pab}/{pb} = {r(cond)}.\n(c) Independent "
                    f"iff P(A|B) = P(A): {r(cond)} vs {pa}, so "
                    f"{'approximately independent' if abs(cond - pa) < .01 else 'not independent'}.")
        return (f"Customer behaviour at {firm}", statement, solution,
                [N("P(at least one of the two)", union),
                 N(f"P({ea} | {eb})", cond),
                 C("Are the events independent?", ["Yes", "No"],
                   0 if abs(cond - pa) < .01 else 1)])
    if level == 2:
        n11, n12 = rng.randint(40, 120), rng.randint(60, 200)
        n21, n22 = rng.randint(20, 90), rng.randint(150, 400)
        tot = n11 + n12 + n21 + n22
        p_resp = (n11 + n21) / tot
        p_resp_young = n11 / (n11 + n12)
        p_young_resp = n11 / (n11 + n21)
        statement = (f"{firm[0].upper() + firm[1:]} ran a campaign. Of the customers under 30, "
                     f"{n11} responded and {n12} did not; of those 30 and "
                     f"over, {n21} responded and {n22} did not.\n(a) Find "
                     f"P(respond).\n(b) Find P(respond | under 30).\n(c) "
                     f"Find P(under 30 | respond).\n(d) Is response "
                     f"independent of age group? Justify.")
        solution = (f"Total = {tot}.\n(a) P(respond) = {n11 + n21}/{tot} = "
                    f"{r(p_resp)}.\n(b) P(respond | <30) = {n11}/"
                    f"{n11 + n12} = {r(p_resp_young)}.\n(c) P(<30 | respond) "
                    f"= {n11}/{n11 + n21} = {r(p_young_resp)}.\n(d) "
                    f"{r(p_resp_young)} vs {r(p_resp)}: "
                    + ("roughly equal, consistent with independence."
                       if abs(p_resp_young - p_resp) < .01 else
                       "they differ, so response depends on age group."))
        return ("Campaign response by age group", statement, solution,
                [N("P(respond)", p_resp),
                 N("P(respond | under 30)", p_resp_young),
                 N("P(under 30 | respond)", p_young_resp),
                 C("Is response independent of age group?", ["Yes", "No"],
                   0 if abs(p_resp_young - p_resp) < .01 else 1)])
    prior = rng.choice([.005, .01, .02, .03])
    sens = rng.choice([.90, .95, .98])
    fpr = rng.choice([.02, .03, .05])
    post1 = prior * sens / (prior * sens + (1 - prior) * fpr)
    post2 = post1 * sens / (post1 * sens + (1 - post1) * fpr)
    statement = (f"A payment company's fraud model flags {pct(sens, 0)} of "
                 f"fraudulent transactions and wrongly flags {pct(fpr, 0)} "
                 f"of legitimate ones. {pct(prior, 1)} of transactions are "
                 f"fraudulent. A transaction is flagged.\nShould analysts "
                 f"block it automatically? A second, independent model with "
                 f"the same accuracy also flags it: how does the picture "
                 f"change? Quantify and recommend.")
    solution = (f"P(fraud | flag) = {prior}x{sens} / ({prior}x{sens} + "
                f"{r(1 - prior, 3)}x{fpr}) = {r(post1)}: most flags are "
                f"false alarms, so blocking automatically would hurt many "
                f"legitimate customers.\nAfter a second independent flag "
                f"(prior = {r(post1)}): P = {r(post2)}.\nRecommendation: "
                f"review single flags manually; consider automatic action "
                f"only when both models agree (posterior {pct(post2)}).")
    return ("Is a fraud alert really fraud?", statement, solution,
            [N("P(fraud | one flag)", post1),
             N("P(fraud | flagged by both models)", post2),
             C("Block automatically after a single flag?", ["Yes", "No"],
               1)])


# --- 3. random variables ------------------------------------------------------

def gen_random_variables(rng, level):
    if level == 1:
        n, p = rng.choice([8, 10, 12, 15]), rng.choice([.1, .2, .25, .3])
        k = max(1, round(n * p))
        pk = stats.binom.pmf(k, n, p)
        statement = (f"Each of the {n} visitors to a showroom independently "
                     f"buys with probability {p}. Let X be the number of "
                     f"buyers.\n(a) Which distribution does X follow?\n(b) "
                     f"Compute P(X = {k}).\n(c) Compute E(X) and Var(X).")
        solution = (f"(a) X ~ Binomial(n={n}, p={p}).\n(b) P(X={k}) = "
                    f"C({n},{k}) {p}^{k} {r(1 - p, 2)}^{n - k} = {r(pk)}.\n"
                    f"(c) E(X) = np = {r(n * p, 3)}; Var(X) = np(1-p) = "
                    f"{r(n * p * (1 - p), 3)}.")
        return ("Buyers in a showroom", statement, solution,
                [N(f"P(X = {k})", pk), N("E(X)", n * p),
                 N("Var(X)", n * p * (1 - p))])
    if level == 2:
        n, p = rng.choice([20, 25, 30]), rng.choice([.05, .08, .1])
        k = rng.choice([2, 3])
        ge = stats.binom.sf(k - 1, n, p)
        lam = rng.choice([3, 4, 5, 6])
        m = lam + rng.choice([2, 3])
        p0, pgt = stats.poisson.pmf(0, lam), stats.poisson.sf(m, lam)
        statement = (f"(1) A supplier's parts are defective with probability "
                     f"{p}, independently. In a batch of {n}, find "
                     f"P(at least {k} defective).\n(2) Complaints arrive at "
                     f"a mean rate of {lam} per hour (Poisson). Find "
                     f"P(no complaint in an hour) and P(more than {m} "
                     f"complaints in an hour).\n(3) Which of these events "
                     f"should trigger an alert, and why?")
        solution = (f"(1) X ~ Bin({n}, {p}); P(X >= {k}) = 1 - P(X <= "
                    f"{k - 1}) = {r(ge)}.\n(2) N ~ Poisson({lam}); P(N=0) = "
                    f"e^-{lam} = {r(p0)}; P(N > {m}) = 1 - P(N <= {m}) = "
                    f"{r(pgt)}.\n(3) Events with small probability under "
                    f"normal operation (here P(N > {m}) = {r(pgt)}"
                    f"{' and P(X >= ' + str(k) + ') = ' + str(r(ge)) if ge < .1 else ''}"
                    f") are reasonable alert triggers.")
        return ("Defects and complaints", statement, solution,
                [N(f"P(at least {k} defective)", ge),
                 N("P(no complaint in an hour)", p0),
                 N(f"P(more than {m} complaints in an hour)", pgt)])
    mu = rng.choice([400, 500, 800, 1200])
    sd = round(mu * rng.uniform(.12, .25))
    stock = round(mu + rng.uniform(.3, .9) * sd)
    level_ = rng.choice([.95, .975, .99])
    p_short = stats.norm.sf(stock, mu, sd)
    need = stats.norm.ppf(level_, mu, sd)
    statement = (f"Weekly demand for a product is approximately Normal with "
                 f"mean {mu} units and standard deviation {sd}. The store "
                 f"currently stocks {stock} units per week.\nHow often will "
                 f"it run out? Management wants a {pct(level_, 1)} service "
                 f"level (probability of not running out): how many units "
                 f"should it stock, and how much extra safety stock is that "
                 f"compared with today?")
    solution = (f"P(D > {stock}) = P(Z > {r((stock - mu) / sd, 3)}) = "
                f"{r(p_short)}: a stock-out in about {pct(p_short)} of "
                f"weeks.\nRequired stock = {mu} + z x {sd} with z = "
                f"{r(stats.norm.ppf(level_), 3)}: {r(need, 1)} units, i.e. "
                f"about {math.ceil(need)}. Extra units vs today: "
                f"{math.ceil(need) - stock}.")
    return ("Setting a service level", statement, solution,
            [N("P(stock-out in a given week)", p_short),
             N(f"Units to stock for a {pct(level_, 1)} service level",
               need, tol=1.5)])


# --- 4. sampling distributions -------------------------------------------

def gen_sampling(rng, level):
    if level == 1:
        mu, sd = rng.choice([(250, 40), (52, 12), (120, 25)])
        n = rng.choice([16, 25, 36])
        a = round(mu + rng.uniform(.5, 1.5) * sd / math.sqrt(n), 1)
        se = sd / math.sqrt(n)
        statement = (f"Basket values at a supermarket are Normal with mean "
                     f"{mu} MAD and standard deviation {sd} MAD. A random "
                     f"sample of {n} baskets is taken.\n(a) What are the "
                     f"mean and standard error of the sample mean?\n(b) "
                     f"Compute P(sample mean > {a}).")
        solution = (f"(a) E(xbar) = {mu}; SE = {sd}/sqrt({n}) = "
                    f"{r(se, 3)}.\n(b) z = ({a} - {mu})/{r(se, 3)} = "
                    f"{r((a - mu) / se, 3)}; P = {r(stats.norm.sf(a, mu, se))}.")
        return ("Average basket value", statement, solution,
                [N("Standard error of the sample mean", se),
                 N(f"P(sample mean > {a})", stats.norm.sf(a, mu, se))])
    if level == 2:
        mu = rng.choice([35, 60, 90])
        sd = mu  # exponential-like skewed data: sd ~ mean
        n = rng.choice([40, 50, 64, 100])
        se = sd / math.sqrt(n)
        lo, hi = round(mu - .8 * se, 1), round(mu + 1.2 * se, 1)
        target = round(se * rng.uniform(.5, .7), 1)
        n_req = math.ceil((sd / target) ** 2)
        statement = (f"Time customers spend on a website is strongly "
                     f"right-skewed, with mean {mu} s and standard deviation "
                     f"{sd} s. An analyst averages a random sample of {n} "
                     f"sessions.\n(a) Can the sample mean be treated as "
                     f"Normal? Why?\n(b) Compute P({lo} < xbar < {hi}).\n(c) "
                     f"What sample size makes the standard error at most "
                     f"{target} s?")
        p_mid = stats.norm.cdf(hi, mu, se) - stats.norm.cdf(lo, mu, se)
        solution = (f"(a) Yes, approximately: by the Central Limit Theorem "
                    f"with n = {n} the sample mean is close to Normal even "
                    f"though the data are skewed.\n(b) SE = {sd}/sqrt({n}) "
                    f"= {r(se, 3)}; P = {r(p_mid)}.\n(c) {sd}/sqrt(n) <= "
                    f"{target} gives n >= ({sd}/{target})^2 = "
                    f"{r((sd / target) ** 2, 1)}, so n = {n_req}.")
        return ("Skewed session times and the CLT", statement, solution,
                [C("Can the sample mean be treated as Normal?",
                   ["Yes, by the Central Limit Theorem",
                    "No, because the data are skewed"], 0),
                 N("Standard error", se),
                 N(f"P({lo} < sample mean < {hi})", p_mid),
                 N("Required sample size", n_req, tol=1)])
    p = rng.choice([.12, .18, .25, .4])
    n = rng.choice([200, 300, 400])
    se = math.sqrt(p * (1 - p) / n)
    c = round(p - rng.uniform(1.2, 2) * se, 3)
    m = rng.choice([.02, .025, .03])
    n_req = math.ceil(p * (1 - p) * (1.96 / m) ** 2)
    statement = (f"{pct(p, 0)} of a telecom operator's customers churn each "
                 f"year. A regional manager surveys {n} customers and will "
                 f"raise an alarm if the sample churn rate is below {c} "
                 f"(suspiciously good data) — how likely is a false alarm? "
                 f"How large must the survey be for the sample rate to be "
                 f"within {m} of the true rate with 95% probability?")
    solution = (f"p-hat is approximately Normal with mean {p} and SE = "
                f"sqrt({p}x{r(1 - p, 2)}/{n}) = {r(se)} (np = {r(n * p, 1)} "
                f"and n(1-p) >= 10).\nP(p-hat < {c}) = P(Z < "
                f"{r((c - p) / se, 3)}) = {r(stats.norm.cdf(c, p, se))}.\n"
                f"Need 1.96 x sqrt(p(1-p)/n) <= {m}: n >= {p}x{r(1 - p, 2)}"
                f"x(1.96/{m})^2 = {r(p * (1 - p) * (1.96 / m) ** 2, 1)}, so "
                f"n = {n_req}.")
    return ("Sampling distribution of a churn rate", statement, solution,
            [N("Standard error of the sample proportion", se),
             N(f"P(sample churn rate < {c})", stats.norm.cdf(c, p, se)),
             N("Required survey size", n_req, tol=1)])


# --- 5. confidence intervals ---------------------------------------------

def gen_confidence(rng, level):
    if level == 1:
        n = rng.choice([64, 81, 100, 144])
        xbar = round(rng.uniform(120, 300), 1)
        s = round(xbar * rng.uniform(.15, .3), 1)
        t = stats.t.ppf(.975, n - 1)
        me = t * s / math.sqrt(n)
        statement = (f"A random sample of {n} online orders has mean value "
                     f"{xbar} MAD and standard deviation {s} MAD.\n(a) "
                     f"Compute the standard error.\n(b) Construct a 95% "
                     f"confidence interval for the mean order value.")
        solution = (f"(a) SE = {s}/sqrt({n}) = {r(s / math.sqrt(n), 3)}.\n"
                    f"(b) t(0.975, {n - 1}) = {r(t, 3)}; margin = "
                    f"{r(me, 3)}; CI = [{r(xbar - me, 2)}, "
                    f"{r(xbar + me, 2)}] MAD.")
        return ("Mean order value", statement, solution,
                [N("Standard error", s / math.sqrt(n)),
                 N("Lower bound of the 95% CI", xbar - me),
                 N("Upper bound of the 95% CI", xbar + me)])
    if level == 2:
        n = rng.choice([12, 15, 18, 20, 25])
        conf = rng.choice([.90, .95, .99])
        xbar = round(rng.uniform(28, 40), 1)
        s = round(rng.uniform(3, 8), 1)
        target = round(xbar + rng.choice([-1, 1]) * rng.uniform(.5, 4), 0)
        t = stats.t.ppf(1 - (1 - conf) / 2, n - 1)
        me = t * s / math.sqrt(n)
        lo, hi = xbar - me, xbar + me
        inside = lo <= target <= hi
        statement = (f"A logistics firm times {n} randomly chosen "
                     f"deliveries: mean {xbar} min, standard deviation {s} "
                     f"min. Its contract promises an average of {target:g} "
                     f"min.\n(a) Construct a {pct(conf, 0)} confidence "
                     f"interval for the mean delivery time.\n(b) Interpret "
                     f"it correctly.\n(c) Is the promised average plausible?")
        solution = (f"(a) t({r(1 - (1 - conf) / 2, 3)}, {n - 1}) = "
                    f"{r(t, 3)}; margin = {r(me, 3)}; CI = [{r(lo, 2)}, "
                    f"{r(hi, 2)}] min.\n(b) We are {pct(conf, 0)} confident "
                    f"the interval captures the true mean: the method "
                    f"captures it in {pct(conf, 0)} of samples (not a "
                    f"probability statement about this fixed interval).\n(c) "
                    f"{target:g} is {'inside' if inside else 'outside'} the "
                    f"interval, so it is "
                    f"{'plausible' if inside else 'not plausible'}.")
        return ("Delivery-time promise", statement, solution,
                [N("Lower bound of the CI", lo),
                 N("Upper bound of the CI", hi),
                 C(f"Is the promised average of {target:g} min plausible?",
                   ["Yes", "No"], 0 if inside else 1)])
    n = rng.choice([300, 400, 500, 600])
    x = round(n * rng.uniform(.15, .45))
    ph = x / n
    se = math.sqrt(ph * (1 - ph) / n)
    m = rng.choice([.02, .025, .03])
    n_plan = math.ceil(ph * (1 - ph) * (1.96 / m) ** 2)
    n_cons = math.ceil(.25 * (1.96 / m) ** 2)
    statement = (f"In a pilot survey, {x} of {n} SME owners say they would "
                 f"subscribe to a new invoicing app. Estimate the market "
                 f"share with a 95% interval, then plan the full survey so "
                 f"the margin of error is at most {m}. Compare the sample "
                 f"size based on the pilot with the conservative choice and "
                 f"say which you would use.")
    solution = (f"p-hat = {x}/{n} = {r(ph)}; SE = {r(se)}; CI = {r(ph)} +/- "
                f"1.96x{r(se)} = [{r(ph - 1.96 * se)}, "
                f"{r(ph + 1.96 * se)}].\nPilot-based n = p-hat(1-p-hat)"
                f"(1.96/{m})^2 = {n_plan}; conservative (p = 0.5) n = "
                f"{n_cons}.\nThe conservative size guarantees the margin "
                f"whatever the true share; the pilot-based size is cheaper "
                f"but relies on the pilot estimate.")
    return ("Market-share survey", statement, solution,
            [N("Lower bound of the 95% CI", ph - 1.96 * se),
             N("Upper bound of the 95% CI", ph + 1.96 * se),
             N("Sample size based on the pilot", n_plan, tol=1),
             N("Conservative sample size (p = 0.5)", n_cons, tol=1)])


# --- 6. hypothesis testing --------------------------------------------------

def gen_hypothesis(rng, level):
    if level == 1:
        mu0 = rng.choice([50, 100, 250])
        n = rng.choice([64, 100, 144])
        s = round(mu0 * rng.uniform(.15, .3), 1)
        xbar = round(mu0 + rng.choice([-1, 1]) * rng.uniform(.5, 3)
                     * s / math.sqrt(n), 1)
        t = (xbar - mu0) / (s / math.sqrt(n))
        p = 2 * stats.t.sf(abs(t), n - 1)
        statement = (f"A juice bottler claims bottles contain {mu0} cl on "
                     f"average. An inspector measures {n} bottles: mean "
                     f"{xbar} cl, standard deviation {s} cl.\n(a) State H0 "
                     f"and H1 (two-sided).\n(b) Compute the test statistic.\n"
                     f"(c) Find the p-value and conclude at the 5% level.")
        solution = (f"(a) H0: mu = {mu0}; H1: mu != {mu0}.\n(b) t = "
                    f"({xbar} - {mu0})/({s}/sqrt({n})) = {r(t, 3)} (df "
                    f"{n - 1}).\n(c) p = {pval_text(p)}; {decision(p)}.")
        return ("Checking a filling claim", statement, solution,
                [N("Test statistic", t), N("p-value", p),
                 C("Decision at the 5% level", REJECT, int(p >= .05))])
    if level == 2:
        mu0 = rng.choice([20, 30, 45])
        n = rng.choice([12, 16, 20])
        s = round(rng.uniform(3, 7), 1)
        xbar = round(mu0 - rng.uniform(.6, 2.6) * s / math.sqrt(n), 1)
        t = (xbar - mu0) / (s / math.sqrt(n))
        p = stats.t.cdf(t, n - 1)
        statement = (f"A new call-routing system should reduce the mean "
                     f"waiting time below the current {mu0} s. In a trial "
                     f"of {n} calls, the mean wait was {xbar} s with "
                     f"standard deviation {s} s.\n(a) State the hypotheses."
                     f"\n(b) Compute the test statistic and p-value.\n(c) "
                     f"Conclude at 5% and explain what a Type I error would "
                     f"mean here.")
        solution = (f"(a) H0: mu >= {mu0} (or = {mu0}); H1: mu < {mu0} "
                    f"(one-sided).\n(b) t = ({xbar} - {mu0})/({s}/sqrt({n}))"
                    f" = {r(t, 3)}, df {n - 1}; one-sided p = "
                    f"{pval_text(p)}.\n(c) {decision(p)}. A Type I error "
                    f"would be concluding the system reduces waiting time "
                    f"when it does not, and rolling it out for nothing.")
        return ("Does the new routing cut waiting time?", statement,
                solution,
                [N("Test statistic", t), N("One-sided p-value", p),
                 C("Decision at the 5% level", REJECT, int(p >= .05))])
    n = rng.choice([4000, 5000, 6000])
    pb = rng.choice([.08, .10, .12])
    lift = rng.uniform(.006, .02)
    xa, xb = round(n * (pb + lift)), round(n * pb)
    need = rng.choice([.005, .01, .015])
    pa_, pb_ = xa / n, xb / n
    pool = (xa + xb) / (2 * n)
    se0 = math.sqrt(pool * (1 - pool) * 2 / n)
    z = (pa_ - pb_) / se0
    p = 2 * stats.norm.sf(abs(z))
    se1 = math.sqrt(pa_ * (1 - pa_) / n + pb_ * (1 - pb_) / n)
    lo, hi = pa_ - pb_ - 1.96 * se1, pa_ - pb_ + 1.96 * se1
    statement = (f"An app tests a new onboarding screen (A) against the "
                 f"current one (B), {n} new users each. A: {xa} users "
                 f"subscribe; B: {xb}. Launching A is worth it only if it "
                 f"lifts the subscription rate by at least "
                 f"{r(100 * need, 1)} percentage point(s). Test whether the "
                 f"rates differ, estimate the lift with a 95% interval and "
                 f"make a recommendation.")
    verdict = ("the whole interval exceeds the required lift: launch."
               if lo >= need else
               "the interval is entirely below the required lift: do not "
               "launch." if hi < need else
               "the interval contains values below the required lift, so "
               "the business case is not established: extend the test.")
    solution = (f"pA = {r(pa_)}, pB = {r(pb_)}; pooled p = {r(pool)}; SE0 = "
                f"{r(se0, 5)}; z = {r(z, 3)}; two-sided p = {pval_text(p)}; "
                f"{decision(p)}.\nUnpooled SE = {r(se1, 5)}; 95% CI for "
                f"pA - pB = [{r(lo)}, {r(hi)}].\nRequired lift {need}: "
                f"{verdict}")
    return ("A/B test with a business threshold", statement, solution,
            [N("z statistic", z), N("Two-sided p-value", p),
             N("Lower bound of the 95% CI for pA - pB", lo),
             N("Upper bound of the 95% CI for pA - pB", hi),
             C("Recommendation", ["Launch", "Do not launch",
                                  "Extend the test"],
               0 if lo >= need else 1 if hi < need else 2)])


# --- 7. categorical data ----------------------------------------------------

def _chi2(table):
    chi2, p, dof, exp = stats.chi2_contingency(table, correction=False)
    return chi2, p, dof, exp


def gen_categorical(rng, level):
    if level == 1:
        t = [[rng.randint(30, 90), rng.randint(30, 90)],
             [rng.randint(30, 90), rng.randint(30, 90)]]
        chi2, p, dof, exp = _chi2(t)
        statement = (f"A survey cross-tabulates contract type with "
                     f"renewal:\n- Monthly contract: renewed {t[0][0]}, not "
                     f"renewed {t[0][1]}\n- Annual contract: renewed "
                     f"{t[1][0]}, not renewed {t[1][1]}\n(a) Compute the "
                     f"expected counts under independence.\n(b) Compute the "
                     f"chi-square statistic and its degrees of freedom.")
        solution = (f"(a) Expected = row total x column total / grand "
                    f"total: {[[r(v, 2) for v in row] for row in exp]}.\n(b) "
                    f"chi2 = sum (O-E)^2/E = {r(chi2, 3)}, df = {dof} "
                    f"(p = {pval_text(p)}).")
        return ("Contract type and renewal", statement, solution,
                [N("Expected count: monthly contract, renewed", exp[0][0]),
                 N("Chi-square statistic", chi2),
                 N("Degrees of freedom", dof, tol=0)])
    regions = ["Casablanca", "Rabat", "Marrakech"]
    if level == 2:
        t = [[rng.randint(40, 120) for _ in regions] for _ in range(2)]
        chi2, p, dof, exp = _chi2(t)
        rows = "\n".join(f"- {lab}: " + ", ".join(
            f"{reg} {v}" for reg, v in zip(regions, row))
            for lab, row in zip(["Chose premium", "Chose basic"], t))
        statement = (f"A retailer records which plan customers chose by "
                     f"region:\n{rows}\n(a) State the hypotheses.\n(b) Carry"
                     f" out a chi-square test of independence at 5%.\n(c) "
                     f"Interpret the result for the marketing team.")
        prem = [t[0][j] / (t[0][j] + t[1][j]) for j in range(3)]
        solution = (f"(a) H0: plan choice is independent of region; H1: it "
                    f"depends on region.\n(b) Expected counts "
                    f"{[[r(v, 1) for v in row] for row in exp]}; chi2 = "
                    f"{r(chi2, 3)}, df = {dof}, p = {pval_text(p)}; "
                    f"{decision(p)}.\n(c) Premium share by region: "
                    + ", ".join(f"{g} {pct(v)}" for g, v in zip(regions, prem))
                    + (". The differences are statistically significant."
                       if p < .05 else ". The differences could be due to "
                       "chance."))
        return ("Plan choice by region", statement, solution,
                [N("Chi-square statistic", chi2),
                 N("Degrees of freedom", dof, tol=0), N("p-value", p),
                 C("Decision at the 5% level", REJECT, int(p >= .05))])
    t = [[rng.randint(20, 110) for _ in range(3)] for _ in range(3)]
    chi2, p, dof, exp = _chi2(t)
    n = sum(map(sum, t))
    v = math.sqrt(chi2 / (n * 2))
    sats = ["Satisfied", "Neutral", "Dissatisfied"]
    chans = ["App", "Branch", "Phone"]
    rows = "\n".join(f"- {c}: " + ", ".join(f"{s} {x}" for s, x in
                                            zip(sats, row))
                     for c, row in zip(chans, t))
    statement = (f"A bank surveys customer satisfaction by service channel:"
                 f"\n{rows}\nIs satisfaction related to channel? Quantify "
                 f"how strong the association is, identify which channel "
                 f"stands out, and advise the bank.")
    shares = [row[2] / sum(row) for row in t]
    worst = chans[shares.index(max(shares))]
    solution = (f"Chi-square test of independence: chi2 = {r(chi2, 3)}, df "
                f"= {dof}, p = {pval_text(p)}; {decision(p)}.\nCramer's V = "
                f"sqrt(chi2/(n x (min(r,c)-1))) = sqrt({r(chi2, 2)}/({n}x2))"
                f" = {r(v, 3)} "
                f"({'weak' if v < .1 else 'modest' if v < .3 else 'moderate or strong'}"
                f" association).\nDissatisfied share: "
                + ", ".join(f"{c} {pct(s)}" for c, s in zip(chans, shares))
                + f". {worst} has the highest dissatisfaction"
                + ("; prioritise it." if p < .05 else
                   ", but the evidence of a real difference is weak."))
    return ("Satisfaction by service channel", statement, solution,
            [N("Chi-square statistic", chi2), N("p-value", p),
             N("Cramer's V", v),
             C("Channel with the highest dissatisfied share", chans,
               chans.index(worst))])


# --- 8. simple regression ---------------------------------------------------

REG_CONTEXTS = [
    ("weekly advertising spend", "thousand MAD", "weekly sales",
     "thousand MAD", (20, 6), (300, 60)),
    ("store floor area", "hundred m2", "monthly revenue", "million MAD",
     (12, 4), (5, 1.5)),
    ("years of experience", "years", "monthly salary", "thousand MAD",
     (8, 4), (18, 5)),
]


def gen_simple_regression(rng, level):
    xl, xu, yl, yu, (mx, sx), (my, sy) = rng.choice(REG_CONTEXTS)
    n = rng.choice([20, 25, 30, 40])
    rr = r(rng.uniform(.35, .85), 2)
    mx = r(mx * rng.uniform(.9, 1.1), 1)
    my = r(my * rng.uniform(.9, 1.1), 1)
    sx = r(sx * rng.uniform(.9, 1.1), 2)
    sy = r(sy * rng.uniform(.9, 1.1), 2)
    b1 = rr * sy / sx
    b0 = my - b1 * mx
    x0 = r(mx + rng.uniform(.3, 1) * sx, 1)
    head = (f"For {n} observations, {xl} (x, {xu}) has mean {mx} and "
            f"standard deviation {sx}; {yl} (y, {yu}) has mean {my} and "
            f"standard deviation {sy}; the correlation is r = {rr}.")
    fit = (f"b1 = r sy/sx = {rr}x{sy}/{sx} = {r(b1)}; b0 = ybar - b1 xbar = "
           f"{r(b0)}.")
    pred = f"yhat({x0}) = {r(b0)} + {r(b1)}x{x0} = {r(b0 + b1 * x0, 3)}."
    if level == 1:
        statement = (f"{head}\n(a) Compute the least-squares slope and "
                     f"intercept.\n(b) Interpret the slope.\n(c) Predict "
                     f"{yl} when {xl} = {x0}.")
        solution = (f"(a) {fit}\n(b) Each extra unit of {xl} is associated "
                    f"with {r(b1)} {yu} more {yl} on average.\n(c) {pred}")
        return (f"{yl.capitalize()} and {xl}", statement, solution,
                [N("Slope b1", b1), N("Intercept b0", b0),
                 N(f"Predicted {yl} at {x0}", b0 + b1 * x0)])
    t = rr * math.sqrt(n - 2) / math.sqrt(1 - rr ** 2)
    p = 2 * stats.t.sf(abs(t), n - 2)
    se_b1 = b1 / t
    if level == 2:
        statement = (f"{head}\n(a) Fit the regression line.\n(b) What "
                     f"share of the variation in {yl} does the model "
                     f"explain?\n(c) Test whether the slope is significant "
                     f"at 5%.")
        solution = (f"(a) {fit}\n(b) R^2 = r^2 = {r(rr ** 2)}, so "
                    f"{pct(rr ** 2)} of the variation.\n(c) t = r sqrt(n-2)"
                    f"/sqrt(1-r^2) = {r(t, 3)}, df {n - 2}, p = "
                    f"{pval_text(p)}; {decision(p)}.")
        return (f"How strongly does {xl} drive {yl}?", statement, solution,
                [N("Slope b1", b1), N("Intercept b0", b0),
                 N("R-squared (decimal)", rr ** 2),
                 N("t statistic for the slope", t),
                 C("Decision at the 5% level", REJECT, int(p >= .05))])
    tc = stats.t.ppf(.975, n - 2)
    far = r(mx + rng.uniform(3.5, 4.5) * sx, 1)
    statement = (f"{head}\nA manager wants to know how much {yl} changes "
                 f"per unit of {xl}, with a 95% interval, how reliable the "
                 f"relationship is, and the predicted {yl} at {xl} = {x0} "
                 f"and at {xl} = {far}. Advise on using these predictions.")
    solution = (f"{fit}\nt for the slope = {r(t, 3)} (df {n - 2}, p = "
                f"{pval_text(p)}); SE(b1) = b1/t = {r(se_b1)}; 95% CI = "
                f"{r(b1)} +/- {r(tc, 3)}x{r(se_b1)} = [{r(b1 - tc * se_b1)}, "
                f"{r(b1 + tc * se_b1)}].\nR^2 = {r(rr ** 2)}.\n{pred}\n"
                f"yhat({far}) = {r(b0 + b1 * far, 3)}, but x = {far} is about "
                f"{r((far - mx) / sx, 1)} standard deviations above the mean "
                f"of the data: an extrapolation, unreliable.")
    return (f"Using a regression of {yl} on {xl}", statement, solution,
            [N("Slope b1", b1),
             N("Lower bound of the 95% CI for the slope",
               b1 - tc * se_b1),
             N("Upper bound of the 95% CI for the slope",
               b1 + tc * se_b1),
             N(f"Predicted {yl} at {x0}", b0 + b1 * x0),
             C(f"Is the prediction at {far} reliable?",
               ["Yes", "No, it is an extrapolation"], 1)])


# --- 9. multiple regression -------------------------------------------------

def gen_multiple_regression(rng, level):
    n = rng.choice([40, 50, 60, 80])
    b = {"Intercept": r(rng.uniform(40, 120), 2),
         "Advertising (k MAD)": r(rng.uniform(1.5, 4), 3),
         "Price (MAD)": r(-rng.uniform(.8, 3), 3),
         "Competitor nearby (1 = yes)": r(-rng.uniform(2, 15), 3)}
    se = {k: r(abs(v) / rng.uniform(1.2, 6), 3) for k, v in b.items()}
    se["Intercept"] = r(b["Intercept"] / rng.uniform(3, 8), 3)
    table = "\n".join(f"- {k}: coefficient {v}, standard error {se[k]}"
                      for k, v in b.items())
    head = (f"A chain regresses weekly sales (thousand MAD) of {n} stores on"
            f" advertising, price and whether a competitor is nearby:\n"
            f"{table}")
    adv, price, comp = 12, 25, 1
    yhat = (b["Intercept"] + b["Advertising (k MAD)"] * adv
            + b["Price (MAD)"] * price + b["Competitor nearby (1 = yes)"]
            * comp)
    if level == 1:
        statement = (f"{head}\n(a) Interpret the advertising coefficient.\n"
                     f"(b) Interpret the competitor coefficient.\n(c) "
                     f"Predict sales for a store with advertising {adv}, "
                     f"price {price} and a competitor nearby.")
        solution = (f"(a) Holding price and competition constant, 1 k MAD "
                    f"more advertising is associated with "
                    f"{b['Advertising (k MAD)']} k MAD more weekly sales.\n"
                    f"(b) Other things equal, stores with a competitor "
                    f"nearby sell {abs(b['Competitor nearby (1 = yes)'])} k "
                    f"MAD less per week.\n(c) yhat = {r(yhat, 3)} k MAD.")
        return ("Reading a sales regression", statement, solution,
                [N("Predicted weekly sales (k MAD)", yhat)])
    df = n - 4
    tc = stats.t.ppf(.975, df)
    lines = []
    for k in b:
        t = b[k] / se[k]
        p = 2 * stats.t.sf(abs(t), df)
        lines.append(f"{k}: t = {r(t, 3)}, p = {pval_text(p)} "
                     f"({'significant' if p < .05 else 'not significant'})")
    a, sa = b["Advertising (k MAD)"], se["Advertising (k MAD)"]
    if level == 2:
        statement = (f"{head}\n(a) Test each slope coefficient at 5% (df = "
                     f"n - 4).\n(b) Give a 95% confidence interval for the "
                     f"advertising effect.\n(c) Which variables would you "
                     f"tell management matter?")
        solution = (f"(a) df = {df}.\n" + "\n".join(lines[1:])
                    + f"\n(b) {a} +/- {r(tc, 3)}x{sa} = [{r(a - tc * sa)}, "
                    f"{r(a + tc * sa)}].\n(c) The significant predictors "
                    f"above; non-significant ones have effects "
                    f"indistinguishable from zero in this sample.")
        return ("Which drivers of sales matter?", statement, solution,
                [N("t statistic for advertising", a / sa),
                 N("Lower bound of the 95% CI for advertising",
                   a - tc * sa),
                 N("Upper bound of the 95% CI for advertising",
                   a + tc * sa)])
    r2_full = r(rng.uniform(.55, .8), 3)
    r2_red = r(r2_full - rng.uniform(.01, .12), 3)
    q, k = 2, 3
    f = ((r2_full - r2_red) / q) / ((1 - r2_full) / (n - k - 1))
    pf = stats.f.sf(f, q, n - k - 1)
    adj = lambda r2, kk: 1 - (1 - r2) * (n - 1) / (n - kk - 1)
    statement = (f"{head}\nThis full model has R^2 = {r2_full}. A reduced "
                 f"model with advertising only has R^2 = {r2_red}. Do price "
                 f"and competition jointly add explanatory power? Compare "
                 f"the models in a way that accounts for their size and "
                 f"recommend one.")
    solution = (f"Partial F test (q = {q} restrictions, df2 = {n - k - 1}):"
                f" F = (({r2_full} - {r2_red})/{q}) / ((1 - {r2_full})/"
                f"{n - k - 1}) = {r(f, 3)}, p = {pval_text(pf)}; "
                f"{decision(pf)}.\nAdjusted R^2: full {r(adj(r2_full, 3))}, "
                f"reduced {r(adj(r2_red, 1))}.\nRecommend the "
                + ("full model: the extra variables add significant "
                   "explanatory power." if pf < .05 else
                   "simpler model: the extra variables do not add "
                   "significant explanatory power."))
    return ("Do price and competition add value?", statement, solution,
            [N("Partial F statistic", f),
             N("Adjusted R-squared of the full model", adj(r2_full, 3)),
             N("Adjusted R-squared of the reduced model", adj(r2_red, 1)),
             C("Recommended model", ["Full model", "Advertising only"],
               int(pf >= .05))])


# --- 10. logistic regression ------------------------------------------------

def gen_logistic(rng, level):
    b0 = r(rng.uniform(-2.5, -.5), 2)
    b1 = r(rng.uniform(.3, .9), 2)
    b2 = r(-rng.uniform(.02, .08), 3)
    head = (f"A telecom operator models the probability of churn with "
            f"logit(p) = {b0} + {b1} x complaints + ({b2}) x tenure "
            f"(months).")
    c1, t1 = rng.randint(1, 4), rng.randint(6, 30)
    eta = b0 + b1 * c1 + b2 * t1
    p1 = 1 / (1 + math.exp(-eta))
    if level == 1:
        statement = (f"{head}\n(a) Compute the linear predictor for a "
                     f"customer with {c1} complaints and {t1} months of "
                     f"tenure.\n(b) Convert it to a churn probability.")
        solution = (f"(a) eta = {b0} + {b1}x{c1} + ({b2})x{t1} = "
                    f"{r(eta)}.\n(b) p = 1/(1 + e^-eta) = {r(p1)}.")
        return ("Churn probability of one customer", statement, solution,
                [N("Linear predictor (logit)", eta),
                 N("Churn probability", p1)])
    or1, or2 = math.exp(b1), math.exp(b2)
    if level == 2:
        statement = (f"{head}\n(a) Compute and interpret the odds ratio for"
                     f" one extra complaint.\n(b) Compute and interpret the "
                     f"odds ratio for 12 extra months of tenure.\n(c) Find "
                     f"the churn probability for a customer with {c1} "
                     f"complaints and {t1} months, and with one more "
                     f"complaint.")
        eta2 = eta + b1
        p2 = 1 / (1 + math.exp(-eta2))
        solution = (f"(a) OR = e^{b1} = {r(or1)}: each extra complaint "
                    f"multiplies the odds of churn by {r(or1, 3)} "
                    f"(+{pct(or1 - 1)}).\n(b) OR = e^({b2}x12) = "
                    f"{r(or2 ** 12)}: a year of tenure changes the odds by "
                    f"{pct(or2 ** 12 - 1)}.\n(c) p = {r(p1)}; with one more "
                    f"complaint p = {r(p2)} (odds ratios are constant, "
                    f"probability changes are not).")
        return ("Odds ratios in a churn model", statement, solution,
                [N("Odds ratio for one extra complaint", or1),
                 N("Odds ratio for 12 extra months", or2 ** 12),
                 N("Churn probability of the customer", p1),
                 N("Churn probability with one more complaint", p2)])
    value = rng.choice([1200, 1800, 2400])
    cost = rng.choice([150, 200, 300])
    save = rng.choice([.3, .4, .5])
    c2, t2 = rng.randint(0, 2), rng.randint(24, 48)
    p2 = 1 / (1 + math.exp(-(b0 + b1 * c2 + b2 * t2)))
    thr = cost / (save * value)
    ev = lambda p: p * save * value - cost
    statement = (f"{head}\nA retention offer costs {cost} MAD and prevents "
                 f"churn for {pct(save, 0)} of customers who would "
                 f"otherwise leave; a retained customer is worth {value} "
                 f"MAD. Customer A: {c1} complaints, {t1} months. Customer "
                 f"B: {c2} complaints, {t2} months. Who should receive the "
                 f"offer? Derive the probability threshold above which the "
                 f"offer pays.")
    solution = (f"pA = {r(p1)}; pB = {r(p2)}.\nExpected gain of an offer = "
                f"p x {save} x {value} - {cost}; it pays when p > {cost}/"
                f"({save}x{value}) = {r(thr)}.\nA: expected gain "
                f"{r(ev(p1), 1)} MAD -> "
                f"{'offer' if p1 > thr else 'no offer'}; B: {r(ev(p2), 1)} "
                f"MAD -> {'offer' if p2 > thr else 'no offer'}.")
    return ("Targeting a retention offer", statement, solution,
            [N("Churn probability of customer A", p1),
             N("Churn probability of customer B", p2),
             N("Probability threshold above which the offer pays", thr),
             C("Who should receive the offer?",
               ["Both", "Only A", "Only B", "Neither"],
               [[3, 2], [1, 0]][p1 > thr][p2 > thr])])


# --- 11. model selection ------------------------------------------------------

def gen_model_selection(rng, level):
    n = rng.choice([80, 100, 150, 200])
    if level == 1:
        ks = [2, 4, 7]
        base = rng.uniform(800, 1500)
        rss = [r(base, 1), r(base * rng.uniform(.80, .9), 1)]
        rss.append(r(rss[1] * rng.uniform(.95, .99), 1))
        aic = [n * math.log(x / n) + 2 * k for x, k in zip(rss, ks)]
        bic = [n * math.log(x / n) + k * math.log(n) for x, k in zip(rss, ks)]
        rows = "\n".join(f"- Model {i + 1}: {k} parameters, RSS = {x}"
                         for i, (k, x) in enumerate(zip(ks, rss)))
        statement = (f"Three linear models are fitted to n = {n} "
                     f"observations:\n{rows}\nUsing AIC = n ln(RSS/n) + 2k "
                     f"and BIC = n ln(RSS/n) + k ln(n), compute both "
                     f"criteria and choose a model under each.")
        best_a = aic.index(min(aic)) + 1
        best_b = bic.index(min(bic)) + 1
        solution = ("\n".join(f"Model {i + 1}: AIC = {r(a, 2)}, BIC = "
                              f"{r(b_, 2)}" for i, (a, b_) in
                              enumerate(zip(aic, bic)))
                    + f"\nAIC chooses model {best_a}; BIC chooses model "
                    f"{best_b} (BIC penalises parameters more heavily).")
        return ("AIC and BIC", statement, solution,
                [N("AIC of model 1", aic[0]), N("BIC of model 1", bic[0]),
                 C("Model chosen by AIC", MODELS3, best_a - 1),
                 C("Model chosen by BIC", MODELS3, best_b - 1)])
    if level == 2:
        ks = [3, 6, 10]
        r2 = [r(rng.uniform(.5, .6), 3)]
        r2.append(r(r2[0] + rng.uniform(.03, .08), 3))
        r2.append(r(r2[1] + rng.uniform(.002, .012), 3))
        adj = [1 - (1 - a) * (n - 1) / (n - k - 1) for a, k in zip(r2, ks)]
        rows = "\n".join(f"- Model {i + 1}: {k} predictors, R^2 = {a}"
                         for i, (k, a) in enumerate(zip(ks, r2)))
        statement = (f"An analyst compares three models for n = {n} "
                     f"stores:\n{rows}\n(a) Why can R^2 not be used to "
                     f"choose between them?\n(b) Compute adjusted R^2 for "
                     f"each.\n(c) Which model do you recommend?")
        best = adj.index(max(adj)) + 1
        solution = ("(a) R^2 never decreases when predictors are added, so "
                    "it always favours the largest model.\n(b) adj R^2 = 1 -"
                    " (1-R^2)(n-1)/(n-k-1): "
                    + ", ".join(f"model {i + 1} {r(a)}" for i, a in
                                enumerate(adj))
                    + f".\n(c) Model {best} has the highest adjusted R^2.")
        return ("R-squared versus adjusted R-squared", statement, solution,
                [N(f"Adjusted R-squared of model {i + 1}", a)
                 for i, a in enumerate(adj)]
                + [C("Recommended model", MODELS3, best - 1)])
    lambdas = [0.01, 0.1, 1, 10, 100]
    best_i = rng.choice([1, 2])
    mse_min = rng.uniform(20, 40)
    se = r(mse_min * rng.uniform(.06, .1), 2)
    mse = []
    for i in range(5):
        d = abs(i - best_i)
        mse.append(r(mse_min * (1 + [0, rng.uniform(.01, .04),
                                     rng.uniform(.15, .3),
                                     rng.uniform(.5, .8)][d]), 2))
    one_se = mse[best_i] + se
    chosen = max(i for i in range(5) if mse[i] <= one_se and i >= best_i)
    rows = "\n".join(f"- lambda = {lam}: CV MSE = {m}"
                     for lam, m in zip(lambdas, mse))
    statement = (f"A lasso model predicting customer lifetime value is tuned"
                 f" by 10-fold cross-validation:\n{rows}\nThe standard error"
                 f" of the CV MSE at its minimum is {se}. Which lambda would"
                 f" you choose and why? What happens to the coefficients as "
                 f"lambda grows, and how would ridge differ?")
    solution = (f"Minimum CV MSE at lambda = {lambdas[best_i]} "
                f"({mse[best_i]}). One-standard-error rule: the largest "
                f"lambda with CV MSE <= {mse[best_i]} + {se} = "
                f"{r(one_se, 2)} is lambda = {lambdas[chosen]}, a simpler "
                f"model with similar accuracy.\nAs lambda grows, lasso "
                f"shrinks coefficients and sets some exactly to zero "
                f"(variable selection); ridge shrinks them towards zero but "
                f"keeps all variables.")
    return ("Tuning a lasso model", statement, solution,
            [C("lambda with the minimum CV MSE", [str(x) for x in lambdas],
               best_i),
             C("lambda chosen by the one-standard-error rule",
               [str(x) for x in lambdas], chosen)])


GENERATORS = {
    "descriptive_statistics": gen_descriptive,
    "probability": gen_probability,
    "random_variables": gen_random_variables,
    "sampling_distributions": gen_sampling,
    "confidence_intervals": gen_confidence,
    "hypothesis_testing": gen_hypothesis,
    "categorical_data": gen_categorical,
    "simple_regression": gen_simple_regression,
    "multiple_regression": gen_multiple_regression,
    "logistic_regression": gen_logistic,
    "model_selection": gen_model_selection,
}


def generate(competency: str, level: int, seed: int | None = None) -> dict:
    """A new practice problem; pass ``seed`` to reproduce one."""
    if competency not in GENERATORS:
        raise ValueError(f"No generator for {competency!r}")
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    if seed is None:
        seed = random.SystemRandom().randrange(10 ** 6)
    rng = random.Random(f"{competency}:{level}:{seed}")
    title, statement, solution, answers = GENERATORS[competency](rng, level)
    return {"id": f"GEN-{competency}-L{level}-{seed}",
            "competency": competency, "level": level, "seed": seed,
            "title": f"{title} ({LEVELS[level]})", "statement": statement,
            "solution": solution, "answers": answers, "generated": True}


def parse_number(text):
    """'0.25', '0,25', '25%', ' 1 250 ' -> float; None if not a number."""
    if text is None:
        return None
    t = str(text).strip().replace(" ", "").replace("\u202f", "")
    percent = t.endswith("%")
    t = t.rstrip("%").replace(",", ".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v / 100 if percent else v


def check_answers(answers: list[dict], responses: list) -> list[bool]:
    """Grade final answers deterministically against computed values.

    A percentage must carry the sign ('25%' is read as 0.25): a bare 25
    is never taken for 0.25, so a wrong number cannot pass as a percentage.
    """
    results = []
    for ans, resp in zip(answers, responses):
        if ans["type"] == "choice":
            results.append(resp is not None and int(resp) == ans["answer"])
            continue
        v = parse_number(resp)
        if v is None:
            results.append(False)
            continue
        results.append(abs(v - ans["value"]) <= ans["tol"] + 1e-9)
    return results
