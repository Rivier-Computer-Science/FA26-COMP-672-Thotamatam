# Acknowledgments and assistance disclosure

## Project and course context

I am Sampath Thotamatam. My approved project asks whether character n-grams make English SMS spam filters more robust to internal letter transpositions. The proposal and instructor feedback establish the research question, controlled representation comparison, success criteria and required clean-to-typo drops and changed-message counts.

## Data and academic sources

- Almeida, T. A., & Hidalgo, J. M. G. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. CC BY 4.0. I use the historical labeled messages as the benchmark and apply my own controlled perturbation workflow.
- Jurafsky, D., & Martin, J. H. (2026). Speech and Language Processing (3rd ed., August 2026 draft), Chapters 2, 4 and 5. https://web.stanford.edu/~jurafsky/slp3/. These chapters motivate tokenization, logistic regression and vector representations.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html. I use the library's TF-IDF, logistic regression, grouped splitting and metric implementations rather than claiming to implement these algorithms from scratch.

## Software

I use Python (https://www.python.org/), NumPy (https://numpy.org/), SciPy (https://scipy.org/), scikit-learn (https://scikit-learn.org/), joblib (https://joblib.readthedocs.io/), threadpoolctl (https://github.com/joblib/threadpoolctl), and Matplotlib (https://matplotlib.org/). Exact dependency versions are recorded in requirements.txt. These packages retain their respective licenses.
