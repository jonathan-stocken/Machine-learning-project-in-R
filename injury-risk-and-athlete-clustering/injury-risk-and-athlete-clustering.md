Ankle Insurance and Sport Nerds machine learning in R
================
Jonathan Stocken
2 October 2026

- [Question 1: Exploratory Data
  Analysis](#question-1-exploratory-data-analysis)
  - [a) Scatter and Box-plots](#a-scatter-and-box-plots)
  - [b) Analysis](#b-analysis)
- [Question 2: Tree based model](#question-2-tree-based-model)
  - [a) Fitting the model](#a-fitting-the-model)
  - [b) Validation and Pruning](#b-validation-and-pruning)
  - [c) Response Curves](#c-response-curves)
  - [d) Analysis](#d-analysis)
- [Question 3: Neural Network Model](#question-3-neural-network-model)
  - [a) Creating training and validation
    matrices](#a-creating-training-and-validation-matrices)
  - [b) Train and plot the Neural
    Network](#b-train-and-plot-the-neural-network)
  - [c) Optimise the regularisation
    parameter](#c-optimise-the-regularisation-parameter)
  - [d) Response Curves](#d-response-curves)
  - [e) Analysis of Response Curves](#e-analysis-of-response-curves)
  - [f) Compare the Two models](#f-compare-the-two-models)
- [Question 4: Unserpervised learning and
  clustering](#question-4-unserpervised-learning-and-clustering)
  - [a) Lloyd’s Algorithm](#a-lloyds-algorithm)
  - [b) Simplified Silhouette](#b-simplified-silhouette)
  - [c) Find Optimal K](#c-find-optimal-k)
  - [d) Analyse the groupings](#d-analyse-the-groupings)
  - [e) Recommendation](#e-recommendation)

# Question 1: Exploratory Data Analysis

## a) Scatter and Box-plots

``` r
par(mfrow = c(1,2))
plot(dat$InjuryCount~ dat$CompoundDist, data = dat, 
     pch = ifelse(dat$Terrain == "TrailMostly", 16  ,4), 
     xlab = "CompoundDist", ylab = "Injury Count", cex = 0.8)
legend("topleft", legend = c("TrailMostly", "Other"), pch = c(16,4))
boxplot(dat$InjuryCount~dat$Terrain, data = dat,
        xlab = "Terrain", ylab = "Injury Count",
        col = c("darkblue","darkred","darkgreen") ,
        varwidth = TRUE )
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/unnamed-chunk-1-1.png" alt="Exploratory data analysis" width="100%" />
<p class="caption">

Exploratory data analysis
</p>

</div>

## b) Analysis

InjuryCount shows a clear positive, non-linear relationship with
CompoundDist, runners with small or negative mileage changes typically
report between 0 and 2 injuries, while counts rise steeply, and vary
more, for increases in mileage changes. Terrain also appears to matter
with TrailMostly runners having the highest median and upper quartile,
as well as the greatest spread, whereas RoadMostly runners are located
lowest ($Q_1 = 0$), with Both lying in between, although this group is
small ($n = 24$). Both changing mileage and running trail seemed to be
associated with a higher injury count both contributing to higher injury
counts among these types of runners.

# Question 2: Tree based model

## a) Fitting the model

``` r
set.seed(1)
model = rpart(InjuryCount~ CompoundDist + Terrain, 
              data = dat, control = rpart.control(cp = 0.01, minsplit = 5))
```

## b) Validation and Pruning

``` r
plotcp(model)
abline(v = 2, lty = 1, col = "red")
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q2b-1.png" alt="Cross-validated relative error against the complexity parameter." width="100%" />
<p class="caption">

Cross-validated relative error against the complexity parameter.
</p>

</div>

``` r
model_pruned = prune.rpart(model, cp = 0.15)
rpart.plot(model_pruned)
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q2b-2.png" alt="Pruned regression tree selected by the 1-SE rule." width="100%" />
<p class="caption">

Pruned regression tree selected by the 1-SE rule.
</p>

</div>

## c) Response Curves

``` r
grid = seq(min(dat$CompoundDist), max(dat$CompoundDist), length = 1000)
grid_both = data.frame(CompoundDist = grid, 
                       Terrain = factor("Both", levels = levels(dat$Terrain)))
grid_TrailMostly = data.frame(CompoundDist =grid, 
                       Terrain =factor("TrailMostly", levels =levels(dat$Terrain)))  
grid_RoadMostly = data.frame(CompoundDist = grid, 
                       Terrain = factor("RoadMostly", levels =levels(dat$Terrain)))

predict_both = predict(model_pruned, newdata = grid_both)
predict_TrailMostly = predict(model_pruned, newdata = grid_TrailMostly)
predict_RoadMostly = predict(model_pruned, newdata = grid_RoadMostly)

plot(predict_both~grid,type = "l", 
     col = "darkblue", ylim =c(min(dat$InjuryCount), max(dat$InjuryCount)),lwd =2)
lines(grid, predict_TrailMostly, type = "l", col = "darkgreen", lwd=2)
lines(grid, predict_RoadMostly, type = "l", col = "darkred",lwd=2)
points(dat$CompoundDist,dat$InjuryCount,col = "grey", pch = 16)
legend("topleft", legend = c("Both", "TrialMostly", "RoadMostly"), 
       col = c("darkblue","darkgreen","darkred"), lty = c(1,1,1), lwd = c(2,2,2))
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q2c-1.png" alt="Response curves for the pruned tree" width="100%" />
<p class="caption">

Response curves for the pruned tree
</p>

</div>

## d) Analysis

Under the pruned tree, CompoundDist is the only risk factor.All three
curves lie on one another the type of Terrain actually has no effect on
predictions contradicting Question 1. This is a consequence of the 1-SE
rule meaning splits involving terrain did not reduce cross-validated
error by more than one standard error.These response curves also show
that change in mileage run only matters if it is below or above 5.4% per
week being approximately 1.1 if it is below and 3.4 if it is above. This
is more a result of the model as you would expect injury count to rise
as mileage increases.

# Question 3: Neural Network Model

## a) Creating training and validation matrices

``` r
set.seed(2025)
N = nrow(dat)
compDist = dat$CompoundDist
both = (dat$Terrain == "Both")*1
Trail = (dat$Terrain == "TrailMostly")*1
Road = (dat$Terrain == "RoadMostly")*1
X = cbind(compDist,both,Trail,Road)
Y = cbind(dat$InjuryCount)
train = sample(N,0.5*N,replace = FALSE)
Xtrain = X[train,, drop =FALSE]
Xval = X[-train,,drop=FALSE]
Ytrain = Y[train,,drop = FALSE]
Yval = Y[-train,,drop=FALSE]
```

## b) Train and plot the Neural Network

``` r
res_train = babynet.fit(Xtrain,Ytrain,
                        h_nodes = c(5,2),
                        lam_learn = 0.01,
                        iterations = 15000,
                        nu_reg = 0,
                        h_activation = "tanh",
                        objective = "squared_error",
                        seed = 1234)
```

``` r
par(mfrow = c(2,2), mar = c(4,4,3,1))
babynet.plot(res_train, type = "objective")
babynet.plot(res_train, type = "diff_objective")
babynet.plot(res_train, type = "gradients")
babynet.plot(res_train, type = "maxgrad")
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q3b-plots-1.png" alt="Penalised objective against iteration." width="100%" />
<p class="caption">

Penalised objective against iteration.
</p>

</div>

Convergence has been reached as the penalised objective function appears
to have leveled out the parameter gradients are all within the bounds
and the differenced objective has settled near zero.

## c) Optimise the regularisation parameter

``` r
n_val = 10
nu= exp(seq(-4, -1, length = n_val))
nu_error = rep(NA, length(nu))

for(i in 1:length(nu)){
  res_train_val = babynet.fit(Xtrain, Ytrain, 
                              h_nodes = c(5,2),
                              lam_learn = 0.01,
                              iterations = 15000,
                              nu_reg = nu[i],
                              reg = "L2",
                              h_activation = "tanh",
                              objective = "squared_error",
                              seed= 1234)
  res_val = babynet.predict(Xval, Yval, model = res_train_val)
  nu_error[i] = res_val$obj
}
```

``` r
nu_best = nu[which.min(nu_error)]
plot(nu,nu_error,type = "b", pch = 16, xlab = "candidate regulation values", 
     ylab = "validation error")
abline(v= nu_best, lty = 2 , col = 'red')
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q3c-plot-1.png" alt="Validation error against the L2-regularisation level." width="100%" />
<p class="caption">

Validation error against the L2-regularisation level.
</p>

</div>

``` r
kable(data.frame(nu = signif(nu_best, 3),
                 ValError = round(min(nu_error), 4)),
      col.names = c("Chosen $\\nu$", "Validation error"),
      caption = "Selected L2-regularisation level.")
```

| Chosen $\nu$ | Validation error |
|-------------:|-----------------:|
|        0.135 |            1.309 |

Selected L2-regularisation level.

Validation error was minimised at v = 0,135. The error varies by less
than 1% across the range considered, so regularisation has only a modest
effect on predictive performance, although the error rises clearly for
$\nu > 0.2$.

## d) Response Curves

``` r
res_final = babynet.fit(X, Y, 
                          h_nodes = c(5,2),
                          lam_learn = 0.01,
                          iterations = 15000,
                          nu_reg = nu_best,
                          reg = "L2",
                          h_activation = "tanh",
                          objective = "squared_error",
                          seed= 1234)
```

``` r
grid = seq(min(dat$CompoundDist), max(dat$CompoundDist), length = 1000)
X_both = cbind(grid,1,0,0)
X_trail = cbind(grid,0,1,0)
X_road = cbind(grid,0,0,1)

pred_both = babynet.predict(X_both, model = res_final)
pred_trail = babynet.predict(X_trail, model = res_final)
pred_road = babynet.predict(X_road, model = res_final)

plot(pred_both$Yhat~grid,col = "darkblue", lty =1, 
     type="l", xlab = "Compound Dist", ylab = "predicted injury count", 
     ylim = c(min(dat$InjuryCount), max(dat$InjuryCount)), 
     xlim = c(min(dat$CompoundDist),max(dat$CompoundDist)), lwd = 2)
lines(pred_trail$Yhat~grid, col = "darkgreen",lty =1, lwd = 2)
lines(pred_road$Yhat~grid, col = "darkred",lty =1, lwd = 2)
legend("topleft", bty = "n",
       legend = c("Both", "TrailMostly", "RoadMostly"),
       col = c("darkblue", "darkgreen", "darkred"),
       lty = c(1, 1, 1), lwd = c(2, 2, 2))
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/q3d-plot-1.png" alt="Response curves for the final regularised (5,2)-network." width="100%" />
<p class="caption">

Response curves for the final regularised (5,2)-network.
</p>

</div>

## e) Analysis of Response Curves

Under this model we can see that there is an increasing relationship
between the CompoundDist variable and the injury count. This increase
only really takes affect around the 0 mark for the CompoundDist so only
after the change in mileage is positive does this start to really
increase the number of injuries seen. This graph also clearly shows a
relationship between the type of terrain and the number of injuries.
With Trial runners having the highest predicted injury counts. This
higher amount of injuries is at its largest when there is a positive
increase in the change in mileage suggesting these two may work
together. The other two terrain of both and Road are close together but
Both lies above road. This may be due to people who run both also run
trail so running trail could still be having an effect here even though
the gap is not large.This model suggests that large mileage increases
and trail running are the greatest causes for injuries.

## f) Compare the Two models

Yes the two models do differ in a very meaningful way as the tree model
does not use terrain in predicting injuries while the neural network
does. Both models agree that the effect of mileage changes only matters
when there is an increase in mileage but the tree model has a single
increase before becoming constant again this is due to the tree only
having a single split. While the neural network models this as a gradual
increase with mileage increasing. To decide on which model to use we
would test both using a set of data neither was trained on or had seen
before and choose the model with the lower prediction error. We cant
compare their errors currently as they were validated using different
data.

# Question 4: Unserpervised learning and clustering

``` r
dat_sn = read.table('SportsNerds2026.txt', header = TRUE)
colnames(dat_sn) = c('Strength', 'Endurance', 'Agility', 'Speed')
X_sports = as.matrix(dat_sn)
```

## a) Lloyd’s Algorithm

``` r
 k_means = function(X_sports, K, iter)
{
  N     = dim(X_sports)[1]
  Mus   = X_sports[sample(1:N, K, replace = FALSE), , drop = FALSE]

  ones  = matrix(1, N, 1)
  dists = matrix(0, N, K)
  error = rep(NA, iter)

  for(i in 1:iter)
  {
    
    dists = dists*0
    for(k in 1:K)
    {
      dists[,k] = rowSums((X_sports - ones %*% Mus[k,])^2) 
    }
    assigned_labels = apply(dists, 1, which.min) 

    
    err_temp = 0
    centroid_dists = apply(dists, 1, min)
    for(k in 1:K)
    {
      if(any(assigned_labels == k))
      {
        wh = which(assigned_labels == k)
        nk = length(wh)
        err_temp = err_temp + nk*sum(centroid_dists[wh])
      }
    }
    error[i] = err_temp

    # Update step
    for(k in 1:K)
    {
      if(any(assigned_labels == k))
      {
        wh = which(assigned_labels == k)
        nk = length(wh)
        Mus[k,] = 1/nk*colSums(X_sports[wh, , drop = FALSE])
      }else{
        
        wh_worst = which.max(centroid_dists)
        Mus[k,]  = X_sports[wh_worst, , drop = FALSE]
      }
    }
  }
  return(list(D = dists, SSQ = error[iter], z = assigned_labels, error = error))
}
```

## b) Simplified Silhouette

``` r
SSC = function(res_k_means){
  r = sqrt(res_k_means$D)   
  z = res_k_means$z
  N = nrow(r)
  K = ncol(r)

  
  if(K == 1)
  {
    return(list(s = rep(NA, N), s_bar_k = NA, s_bar_overall = NA))
  }

 
  r_sorted = t(apply(r, 1, sort))
  r1 = r_sorted[,1]   
  r2 = r_sorted[,2]

 
  s = (r2 - r1)/r2

  
  s_bar_k = rep(NA, K)
  for(k in 1:K)
  {
    if(any(z == k))
    {
      s_bar_k[k] = mean(s[z == k])
    }
  }

  
  s_bar_overall = mean(s)

  return(list(s = s, s_bar_k = s_bar_k, s_bar_overall = s_bar_overall))
}
```

## c) Find Optimal K

``` r
set.seed(2026)
K = 6
SSQ = rep(NA,K)
s_bar_overall = rep(NA, K)
for (i in 1:K){
  res = k_means(X_sports,i,20)
  SSQ[i] = res$SSQ
  s_bar_overall[i] = SSC(res)$s_bar_overall
}

par(mfrow = c(1, 2))

plot(1:6, SSQ, type = "b", pch = 16,
     xlab = "Number of clusters", ylab = "Within cluster SSQ",
     main = "Within-cluster sum of squares")

plot(1:6, s_bar_overall, type = "b", pch = 16,
     xlab = "Number of clusters", ylab = "Overall average silhouette",
     main = "Simplified silhouette score", ylim = c(0,1))
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/unnamed-chunk-10-1.png" alt="Within-cluster sum of squares (left) and overall average simplified silhouette score (right) for K = 1 to 6." width="100%" />
<p class="caption">

Within-cluster sum of squares (left) and overall average simplified
silhouette score (right) for K = 1 to 6.
</p>

</div>

The plot for SSQ drops quickly from K = 1 to 3 and levels off at K = 4
suggesting that adding extra clusters reduces the SSQ by a small amount
and does not find any new groups. Looking at the overall average
simplified silhouette scores graph the maximum is reached at K = 4
meaning on average at 4 clusters the observations are closest to their
centroids.

## d) Analyse the groupings

``` r
set.seed(2026)
for(i in 1:3) k_means(X_sports, i, 20)  
res4 = k_means(X_sports, 4, 20)

sil4 = SSC(res4)
K    = 4
cols = adjustcolor(c("steelblue", "darkorange", "forestgreen", "firebrick"),
                   alpha.f = 0.5)


ord   = order(res4$z, -sil4$s)
z_ord = res4$z[ord]


bp = barplot(sil4$s[ord], col = cols[z_ord], border = NA, space = 0,
             ylim = c(0, 1.25), xlab = "Observations (grouped by cluster)",
             ylab = expression(s[i]), main = "Simplified silhouette plot (K = 4)")
abline(h = sil4$s_bar_overall, lty = 2)


for(k in 1:K)
{
  x_mid = mean(bp[z_ord == k])
  y_top = max(sil4$s[ord][z_ord == k]) + 0.05
  text(x_mid, y_top, labels = bquote(bar(s)[.(k)] == .(round(sil4$s_bar_k[k], 3))))
}

legend("topright", fill = cols, bty = "n", legend = paste("Cluster", 1:K))
```

<div class="figure" style="text-align: center">

<img src="injury-risk-and-athlete-clustering_files/figure-gfm/unnamed-chunk-11-1.png" alt="Simplified silhouette plot for K = 4." width="100%" />
<p class="caption">

Simplified silhouette plot for K = 4.
</p>

</div>

Yes, the groupings are well separated with the average for the
simplified silhouette score being around 0.7. This means that the
observations are much closer to their own centroid than to the next
nearest one. There are three clusters with high Simplified silhouette
scores suggesting that these clusters do well to capture the grouping of
the data. However, cluster 2 is weak with a lower simplified silhouette
score.

## e) Recommendation

``` r
profiles = aggregate(X_sports, by = list(Cluster = res4$z), FUN = mean)
profiles$n = as.vector(table(res4$z))

kable(profiles, digits = 2,
      col.names = c("Cluster", "Strength", "Endurance", "Agility", "Speed", "$n_k$"),
      caption = "Average performance scores 
      (cluster centroids) and cluster sizes for the K = 4 groupings.")
```

| Cluster | Strength | Endurance | Agility | Speed | $n_k$ |
|--------:|---------:|----------:|--------:|------:|------:|
|       1 |     0.99 |     -2.87 |   -3.27 | -0.89 |    21 |
|       2 |     0.48 |      0.55 |   -2.09 | -2.88 |    30 |
|       3 |    -2.24 |      2.24 |   -1.72 | -2.99 |    41 |
|       4 |    -0.59 |     -1.00 |    1.59 | -0.49 |    39 |

Average performance scores (cluster centroids) and cluster sizes for the
K = 4 groupings.

There should be four different training programs to match the four
clusters found in the data as each athlete in the same cluster has
similar scores for the four physical performance metrics. Table 2 gives
the mean score for each of the four metrics in each of the four
clusters.Those in cluster 1 have high strength but low endurance agility
and high speed. Thus, a program more centered around cardiovascular
growth and overall fitness would be best this might include running and
cycling. Athletes in cluster 2 have high strength and endurance but low
agility and speed these athletes may be rugby players and would benefit
most from speed and fast paced training. Those in cluster 3 have high
endurance and low everything else these may be long distance runners so
speed, sprint and interval training is best. Athletes in cluster 4 have
low strength and endurance but above average agility and speed.Endurance
is the worst of their four metrics so endurance training would benefit
them most.
