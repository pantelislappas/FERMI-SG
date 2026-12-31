"""Aggregate-informed synthetic population model (experimental).

Conditional quantile marginals, explicit zero atoms, and a fitted Gaussian
copula for numeric features. Uses no reference rows, identifiers or text.
"""
import hashlib
import json
import math
import numpy as np
from scipy.special import ndtr

NUMERIC=("followers_count","following_count","average_posts_per_day","account_age_days")
BINARY=("description_present","geo_enabled","language_present","location_present")
GROUPS=("human","bot")
QUANTILES=(.05,.25,.50,.75,.95,.99)
MODEL_KIND="quantile_gaussian_copula_v1"

def require(condition,message):
    if not condition:raise ValueError(message)

def model_digest(model):
    return hashlib.sha256(json.dumps(model,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def fit_marginal(item,feature):
    """Approximate the inverse CDF in log1p space from aggregate percentiles."""
    z=float(item["zero_fraction"])
    q=np.array([item["quantiles"][f"p{int(p*100):02d}"] for p in QUANTILES],dtype=float)
    require(0<=z<.99 and np.all(np.isfinite(q)) and np.all(q>=0) and np.all(np.diff(q)>=0),
            f"Unsupported or invalid reference marginal: {feature}")
    # Anchor strictly positive quantiles beyond the estimated point mass at zero.
    positive=[(p,math.log1p(v)) for p,v in zip(QUANTILES,q) if p>z and v>0]
    require(len(positive)>=2 and positive[-1][0]==.99, f"Insufficient positive quantiles: {feature}")
    minimum=.0001 if feature=="average_posts_per_day" else 1.
    p1,x1=positive[0]; p2,x2=positive[1]
    lower=max(math.log1p(minimum), x1+(z-p1)*(x2-x1)/(p2-p1))
    lower=min(lower,x1)
    return {"zero_fraction":z,"probability_knots":[z,*[p for p,x in positive],1.0],
            "log1p_value_knots":[lower,*[x for p,x in positive],positive[-1][1]],
            "upper_bound":float(q[-1]),"minimum_positive":minimum,
            "integer":feature!="average_posts_per_day"}

def marginal_sample(u,m):
    u=np.asarray(u,dtype=float)
    x=np.expm1(np.interp(u,m["probability_knots"],m["log1p_value_knots"]))
    x=np.clip(x,m["minimum_positive"],m["upper_bound"])
    if m["integer"]:x=np.rint(x)
    else:x=np.round(x,4)
    # Discreteness of counts is respected without increasing the zero atom.
    return np.where(u<=m["zero_fraction"],0.,x)

def pair_latent_corr(target,m1,m2,z1,z2):
    """Fit latent rho by deterministic common-random-number bisection."""
    x=np.log1p(marginal_sample(ndtr(z1),m1))
    def corr(rho):
        y=np.log1p(marginal_sample(ndtr(rho*z1+math.sqrt(1-rho*rho)*z2),m2))
        return float(np.corrcoef(x,y)[0,1])
    lo,hi=-.98,.98
    if target<=corr(lo):return lo
    if target>=corr(hi):return hi
    for _ in range(19):
        middle=(lo+hi)/2
        if corr(middle)<target:lo=middle
        else:hi=middle
    return (lo+hi)/2

def positive_correlation(matrix):
    """Symmetric eigenvalue clipping, then normalise to unit diagonal."""
    a=(np.asarray(matrix)+np.asarray(matrix).T)/2
    eigen,vectors=np.linalg.eigh(a)
    a=(vectors*np.maximum(eigen,1e-6))@vectors.T
    scale=np.sqrt(np.diag(a))
    a=a/scale[:,None]/scale[None,:]
    np.fill_diagonal(a,1.)
    return (a+a.T)/2

def fit_account_model(profile,seed=2026,fit_samples=20000):
    """Fit only the singleton-identifier reference aggregates."""
    require(isinstance(fit_samples,int) and fit_samples>=2000,"fit_samples must be at least 2000")
    src=profile["account_reference"]["singleton_sensitivity"]
    rng=np.random.default_rng(seed)
    models={}
    for group in GROUPS:
        ref=src[group]
        margins={f:fit_marginal(ref["numeric"][f],f) for f in NUMERIC}
        rates={f:float(ref["binary"][f]["positive_fraction"]) for f in BINARY}
        require(all(0<=v<=1 for v in rates.values()),"Invalid reference binary probability")
        refcorr=ref["numeric_correlations"]
        require(tuple(refcorr["features"])==NUMERIC,"Unexpected reference correlation feature order")
        target=np.asarray(refcorr["pearson_matrix"],dtype=float)
        require(target.shape==(4,4) and np.all(np.isfinite(target)) and np.all(np.abs(target)<=1.0000001),
                "Invalid reference correlation matrix")
        latent=np.eye(4)
        for i in range(4):
            for j in range(i+1,4):
                z1,z2=rng.standard_normal((2,fit_samples))
                latent[i,j]=latent[j,i]=pair_latent_corr(target[i,j],margins[NUMERIC[i]],margins[NUMERIC[j]],z1,z2)
        projected=positive_correlation(latent)
        models[group]={"reference_rows":ref["rows"],"marginals":margins,"binary_rates":rates,
                       "target_log1p_pearson":target.tolist(),"fitted_pairwise_latent":latent.tolist(),
                       "latent_correlation":projected.tolist(),
                       "max_projection_adjustment":float(np.max(np.abs(projected-latent)))}
    hashes=[s["sha256"] for s in profile.get("source_files",[]) if s["name"]=="twitter_human_bots_dataset.csv"]
    model={"kind":MODEL_KIND,"version":"0.1.0","reference_subset":"singleton identifiers with valid account labels",
           "source_account_sha256":hashes[0] if hashes else None,
           "fit_seed":seed,"fit_samples_per_pair":fit_samples,"numeric_order":list(NUMERIC),"binary_order":list(BINARY),
           "tail_policy":"positive lower tail extrapolated in log1p space; top tail capped at p99",
           "binary_policy":"independent conditional Bernoulli draws; binary dependencies not fitted",
           "class_mixture_policy":"independent configurable synthetic bot prevalence",
           "classes":models,"status":"experimental internal reference-derived parameters; public release pending permission"}
    validate_account_model(model)
    return model

def validate_account_model(m):
    require(m["kind"]==MODEL_KIND and tuple(m["numeric_order"])==NUMERIC and tuple(m["binary_order"])==BINARY,
            "Unknown model format or feature order")
    for group in GROUPS:
        g=m["classes"][group];r=np.asarray(g["latent_correlation"],dtype=float)
        require(r.shape==(4,4) and np.all(np.isfinite(r)) and np.allclose(r,r.T,atol=1e-10)
                and np.allclose(np.diag(r),1,atol=1e-10) and np.min(np.linalg.eigvalsh(r))>0,
                f"Invalid latent correlation for {group}")
        for f in NUMERIC:
            v=g["marginals"][f];p=np.asarray(v["probability_knots"]);q=np.asarray(v["log1p_value_knots"])
            require(p.size==q.size and p.size>=3 and np.all(np.isfinite(p)) and np.all(np.isfinite(q))
                    and np.all(np.diff(p)>0) and np.all(np.diff(q)>=-1e-12) and p[0]==v["zero_fraction"]
                    and 0<=p[0]<1 and p[-1]==1 and np.all(q>=0) and math.isfinite(v["upper_bound"])
                    and 0<v["minimum_positive"]<=v["upper_bound"],f"Invalid marginal: {group}/{f}")
        require(all(0<=g["binary_rates"][f]<=1 for f in BINARY),f"Invalid binary rates: {group}")

def informed_population(n,rng,c,prefix,model):
    """Generate fresh independent synthetic IDs using fitted aggregate model."""
    validate_account_model(model)
    require(n>0 and 0<c["bot_prevalence"]<1,"Invalid population configuration")
    is_bot=(rng.random(n)<c["bot_prevalence"]).astype(int)
    numeric=np.zeros((n,len(NUMERIC)));binary=np.zeros((n,len(BINARY)),dtype=int)
    for code,group in enumerate(GROUPS):
        inds=np.flatnonzero(is_bot==code)
        if len(inds)==0:continue
        g=model["classes"][group]
        L=np.linalg.cholesky(np.asarray(g["latent_correlation"]))
        u=ndtr(rng.standard_normal((len(inds),4))@L.T)
        for j,f in enumerate(NUMERIC):numeric[inds,j]=marginal_sample(u[:,j],g["marginals"][f])
        binary[inds,:]=(rng.random((len(inds),4))<np.array([g["binary_rates"][f] for f in BINARY])).astype(int)
    rows=[]
    for i,bot in enumerate(is_bot):
        a={"account_id":f"{prefix}{i:06d}","true_bot":int(bot)}
        a.update({f:int(binary[i,j]) for j,f in enumerate(BINARY)})
        a.update({f:float(numeric[i,j]) if f=="average_posts_per_day" else int(numeric[i,j])
                  for j,f in enumerate(NUMERIC)})
        a["account_age_days"]=max(1,a["account_age_days"])
        a["tweet_count"]=max(0,round(a["account_age_days"]*a["average_posts_per_day"]))
        a["user_created_at"]=str(c["year"]-a["account_age_days"]//365)
        # Match the baseline column order for consistent export and reuse.
        rows.append({k:a[k] for k in ("account_id","true_bot","description_present","followers_count",
                    "following_count","geo_enabled","language_present","location_present",
                    "average_posts_per_day","account_age_days","tweet_count","user_created_at")})
    return rows

def compare_population(rows,profile):
    """Aggregate fidelity; same reference used for fitting, not holdout validation."""
    target=profile["account_reference"]["singleton_sensitivity"]
    result={}
    for code,group in enumerate(GROUPS):
        rr=[a for a in rows if a["true_bot"]==code]
        require(len(rr)>=20,f"Too few synthetic {group} accounts for comparison")
        a=np.array([[r[f] for f in NUMERIC] for r in rr],dtype=float)
        quantiles=np.quantile(a,QUANTILES,axis=0)
        ref=np.array([[target[group]["numeric"][f]["quantiles"][f"p{int(q*100):02d}"]
                       for f in NUMERIC] for q in QUANTILES],dtype=float)
        corr=np.corrcoef(np.log1p(a),rowvar=False)
        valid_pairs=np.isfinite(corr)[np.triu_indices(4,1)]
        diff=np.abs(corr-np.array(target[group]["numeric_correlations"]["pearson_matrix"]))[np.triu_indices(4,1)]
        require(all(valid_pairs),"A constant simulated feature prevented correlation comparison")
        zero=np.mean(a==0,axis=0)
        refzero=np.array([target[group]["numeric"][f]["zero_fraction"] for f in NUMERIC])
        rates=np.mean([[r[f] for f in BINARY] for r in rr],axis=0)
        ref_rates=np.array([target[group]["binary"][f]["positive_fraction"] for f in BINARY])
        result[group]={"n":len(rr),
                       "mean_abs_log1p_quantile_error":float(np.mean(np.abs(np.log1p(quantiles)-np.log1p(ref)))),
                       "mean_abs_zero_fraction_error":float(np.mean(np.abs(zero-refzero))),
                       "mean_abs_log1p_correlation_error":float(np.mean(diff)),
                       "mean_abs_binary_rate_error":float(np.mean(np.abs(rates-ref_rates))),
                       "features":{f:{"reference_quantiles":ref[:,i].tolist(),"synthetic_quantiles":quantiles[:,i].tolist(),
                                      "reference_zero_fraction":float(refzero[i]),"synthetic_zero_fraction":float(zero[i])}
                                   for i,f in enumerate(NUMERIC)},
                       "reference_binary_rates":dict(zip(BINARY,ref_rates.tolist())),
                       "synthetic_binary_rates":dict(zip(BINARY,rates.tolist())),
                       "synthetic_log1p_pearson":corr.tolist()}
    return result
