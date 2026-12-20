### Claim support audit

Codex reviewed the first five non-abstaining regression outputs in manifest order against the cited sentence and the question. The criterion for support is that the cited passage establishes the requested fact, including necessary conditions. This is an assistant review of five cases. Independent human review is pending.

1. **Ambiguous · 1606.07043:c0000 · Abstract · E1**
   Asked which corpora. Claim “two distinct corpora”. Quote “We give a preliminary evaluation of Anchored CorEx, showing that it produces more coherent and interpretable topics on two distinct corpora.” The count is supported, but neither corpus is named.
2. **Unsupported · 1904.02954:c0018 · Conclusion · E1**
   Asked which downstream tasks. Claim “downstream tasks”. Quote “In our experiments, we observed significant performance differences in downstream tasks for the three biLM layers.” The phrase repeats the category and identifies no task.
3. **Unsupported · 1910.10762:c0000 · Abstract · E1**
   Asked for sizes. Claim “datasets”. Quote “Here, we experiment with pretraining on datasets of varying sizes, including languages related and unrelated to the AST source language.” No size or unit is supplied.
4. **Unsupported · 1909.01860:c0013 · Experimental Results and Analysis · E1**
   Asked about duration. The delivered extract was “We considered the following three models for our experiments, 1) the baseline Vanilla VQA model BIBREF0 which uses the VGG16 CNN architecture BIBREF2 and LSTMs BIBREF6, 2) the Stacked Attention Networks BIBREF11 architecture, and 3) the 2017 VQA challenge winner Teney et al.” The selector split at an abbreviation. No training time appears. Both references label this unanswerable.
5. **Unsupported · 2004.04478:c0000 · Abstract · E1**
   Asked to enumerate 20 domains. Delivered quote “In this paper, we investigate text similarity metrics to facilitate source domain selection for CDSA.” It describes the selection problem and gives no list.

**0/5 fully responsive, 1 ambiguous, 4 unsupported as answers.** All five outputs can be located in the cited text. Presence alone is a poor test of responsiveness. Future work should require the requested answer type and test on a fresh sample.
