# t-SNE 101: Your Favorite Plot Is Lying to You

*I planted clusters whose sizes and distances I set myself, ran t-SNE, and watched it draw the tiny cluster as big as the giant and plot the two closest groups as far apart as the two farthest. Its errors follow from how it works, and I measured each one against the truth I planted.*

A t-SNE plot is one of the most convincing pictures in data science. You hand one function thousands of points in 50 or 500 dimensions, and it returns a flat picture where similar points gather into tight, colorful islands with clean water between. People read it like a map: a big island is a large group, a wide gap means real dissimilarity, and the island count is the cluster count.

**Almost every one of those readings is wrong.**

I can say that because I stopped trusting the plot and started grading it. When I build the points myself, from clusters whose size and spacing I control, I know the truth before I run anything. The plot misreports the size of each cluster, the distance between clusters, and how many there are. What survives is which points are near which, which is useful and far narrower than the claims people hang on it.

Everything here runs on two CPUs in a free Codespace, no GPU, in plain numpy and scikit-learn, plus umap-learn for one comparison. I like t-SNE and use it; this is about what to trust it for.

## Six clean islands

I made six clusters in ten dimensions and ran t-SNE, which places every point on a flat plane (the embedding). You get the picture everyone has seen: six clean islands, each a different color.

![t-SNE of six clusters in ten dimensions, drawn as six clean, well-separated islands.](outputs/figures/01_beautiful_tsne.png)

*The six planted clusters flattened to a plane. It looks authoritative, and most of what it implies is false.*

This is not a synthetic effect. Run it on the 1,797 handwritten digits everyone benchmarks on, 64 pixels each, and you get the plot from a hundred talks: one island per digit.

![t-SNE of 1,797 handwritten digits, forming ten islands roughly one per digit.](outputs/figures/01_digits_tsne.png)

*The same method on the 1,797 digits, one blob per class.*

Both invite the same three readings, size and distance and count, and the rest of this piece takes them apart.

## I built it from scratch

t-SNE is less complicated than its reputation suggests. It has two halves. The first puts a small bell-shaped falloff around each point, so close points count for a lot and far ones for almost nothing, sized so every point keeps about the same number of meaningful neighbors. That target count is the perplexity, the one knob everyone has heard of. The second half lays the points on the plane and nudges them until the neighbor weights there, large for a close pair and tiny for a far one, match the weights from the original data. Making the two agree is the whole objective, the mismatch score t-SNE minimizes:

```python
# X: your data.  Y: its layout on the plane.
P = joint_affinities(X, perplexity=20)   # neighbor weights in the original data
Q = low_dim_affinities(Y)                # neighbor weights in the plane
# the objective: make Q match P (their KL divergence), and minimize it
```

I wrote every piece by hand and checked it against scikit-learn: same clusters, same neighbor score within a couple of percent. The giveaway is in the weights. About 69 percent fall below 1e-6, because points that are not neighbors barely register, so far-apart pairs add almost nothing to the objective and how far apart distant groups land is barely constrained.

**Global structure is not in the objective, so whatever survives comes from where the optimizer started.**

![The t-SNE objective falling over a thousand iterations as the embedding forms.](outputs/figures/02_kl_convergence.png)

*The objective falls as the embedding forms. It only ever measured local neighbors, so the space between clusters is left to chance.*

## The first lie: a cluster's size

Size is the easiest to catch. I made three clusters with the same number of points (150 each) but very different spreads: A huge and loose, B tiny and tight and more than 10 times smaller across, C in between. Then I measured each blob's radius in the picture.

```python
size = measure_size_distortion(planted, Y)
size.true_radii      # [24.6, 1.9, 9.1]   the spreads I planted
size.plotted_radii   # [ 4.1, 4.1, 4.2]   what the plot drew
```

The true spreads differ by a factor of about 13. The plotted ones are identical to within a few percent, and the tiny cluster comes out at 101 percent of the giant. To hand every point the same number of neighbors, t-SNE spreads the tight cluster out and squeezes the loose one in. It equalizes density, and that throws size away.

![Three clusters of very different true spread drawn at the same size.](outputs/figures/03_size_embedding.png)

*A, B, and C were planted at very different spreads. On the plot they come out the same size.*

So blob size tells you how t-SNE equalized density. It says nothing about how big the group really is.

## The second lie: the distance between clusters

Size gets erased; distance gets scrambled, which is worse, because distance is what people read most confidently. I placed six tight clusters at distances I chose, some close and some far, and compared each planted distance to the one in the plot.

I ran this from a random start, t-SNE's hardest setting for global structure, and the correlation between planted and plotted distance was 0.22, almost nothing (the full scatter is in the repo). Switch the start to PCA, scikit-learn's default since version 1.2, and much of the distance comes back, but only because PCA hands t-SNE a global layout to begin from, not because t-SNE keeps it. Seed and perplexity still reshuffle the rest.

The ranking collapses. I drew a solid line between the two clusters I planted closest together and a dashed line between the two I planted farthest apart. The pair I planted closest came out about as far apart on the plot as the pair I planted farthest. Read distance off the gaps and you cannot tell near from far.

![The six-cluster embedding with the planted-closest pair drawn about as far apart as the planted-farthest pair.](outputs/figures/04_distance_flip.png)

*Solid line: the pair I planted closest. Dashed: the pair I planted farthest. The plot draws them about the same distance apart.*

t-SNE also invents structure that was never there. I gave it one smooth, bell-shaped blob with no clusters in it, at a low perplexity of 4, and it broke into clumps and filaments. Run k-means, which splits points into a set number of groups, and it reports a silhouette (a cluster-tightness score) of about 0.39, which sounds like real clusters. But even PCA scores about 0.35 on the same blob, so that number mostly reflects k-means partitioning noise. Check the picture before you trust the silhouette; low perplexity sharpens the clumping, which is why you report the perplexity you used.

![A single Gaussian blob staying one cloud under PCA and breaking into spurious clumps under t-SNE.](outputs/figures/04_blobs_from_noise.png)

*Left, one smooth cloud, the real data. Right, t-SNE at perplexity 4 breaks it into clumps.*

**Gaps and island counts can come from the layout algorithm, so they are not evidence about the data.**

## There is no single plot

Everything so far used one perplexity and one random seed. Change either and the layout rearranges, so there is no single t-SNE plot of a dataset, only a family, and you are looking at one member.

I built data with a hierarchy: three groups, each split in two, six clumps in all. At low perplexity t-SNE resolves all six; raise it toward the default of 30 and the sub-clumps fuse until only three remain. The apparent count slid from six to three, and all I changed was a setting.

![A grid of the same data at five perplexities, the apparent cluster count sliding from six to three.](outputs/figures/05_perplexity_grid.png)

*The same dataset at five perplexities. The number of clusters you would report depends on the knob.*

The seed matters just as much: same data and perplexity, five starting seeds, five different layouts. I measured the movement with Procrustes disparity, which reads 0 for identical shapes and 1 for completely different ones. Against the perplexity-30 layout the sweep reached 0.76; across seeds, against seed 0, it reached 0.67. A conclusion that only holds at one perplexity and one seed says more about your settings than your data.

![The same data at a fixed perplexity under five seeds, each a different arrangement.](outputs/figures/05_seed_grid.png)

*Five seeds give five different layouts (Procrustes up to 0.67). The arrangement depends on the seed.*

## What it keeps

The one thing t-SNE does well is local neighbors. To test that I used a swiss roll, a 2D sheet curled up inside 3D space, where I know which points are near each other. Trustworthiness (k=10) counts how many of each point's plotted neighbors were real neighbors in the original data. t-SNE scores about 0.999, UMAP (a newer cousin) about 0.998, and PCA 0.875. The metric saturates near 1 for any decent embedding, so 0.999 is not the interesting number. PCA already slipping to 0.875 is, and the real gap shows up on distance.

![PCA, t-SNE, and UMAP embeddings of the swiss roll side by side, colored by position along the roll.](outputs/figures/06_method_compare.png)

*PCA flattens the roll, overlapping its layers and blurring the local color gradient. t-SNE and UMAP keep the gradient and tear the shape apart.*

On distance the order reverses. Correlating all pairwise distances on the roll, PCA scores about 0.81, t-SNE about 0.62, and UMAP about 0.31 (default UMAP, n_neighbors 15, whose global behavior depends heavily on that setting). This is a different measurement from the 0.22 in the cluster demo, which correlated six cluster-center distances, so do not read it as the same number improving. No method wins both local and global. Choose by whether your question is about neighbors or about overall geometry.

## How to read it without fooling yourself

These failures come from the objective, which scores only local neighbors; no patch removes them. Here is how I use the plot in practice:

- Read who is near whom, and nothing else off the plot: not size, not spacing, not counts. If a quantity matters, measure it on the original data.
- Report the perplexity and the seed, and show more than one of each.
- Confirm any cluster on the original features before you believe it. The picture can manufacture groups.
- When you care about distance or geometry, use PCA, or at least run it beside t-SNE.

UMAP and other embeddings need the same care: each optimizes a goal, and t-SNE's goal is a clean local neighborhood. **t-SNE is excellent at showing which points are neighbors and unreliable for size and distance. Use it to raise questions, then check the answers on the real data.**

The whole project is on GitHub: the from-scratch algorithm, the planted-truth generators, and the six notebooks behind every figure. Clone it and rerun any claim here; it all runs on two CPUs, no GPU.

https://github.com/Dima806/tsne_101

It sits next to three more hands-on 101 projects. Why high-dimensional data has to be projected at all:

https://github.com/Dima806/curse_of_dimensionality_101

The vectors people most often feed to t-SNE:

https://github.com/Dima806/embeddings_101

A race between t-SNE, PCA, UMAP, and the rest on data whose structure is known:

https://github.com/Dima806/dim_reduction_arena
