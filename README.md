<p align="center">
  <a href=""><img alt="logo" src="docs/logo/logo.png" width="30%"></a>
</p>



# What is VeBNN?

| [**GitHub**](https://github.com/bessagroup/VeBNN)
| [**ICML 2026 (PMLR)**](https://proceedings.mlr.press/v306/yi26a.html) | [**arXiv**](https://arxiv.org/abs/2505.02743) |
[**Documentation**](https://bessagroup.github.io/VeBNN/)|

## Summary

`VeBNN` provides the implementation for the paper [Cooperative Variance Estimation and Bayesian Neural Networks for Disentangling Aleatoric and Epistemic Uncertainties](https://proceedings.mlr.press/v306/yi26a.html), published at the 43rd International Conference on Machine Learning (ICML 2026).



## Statement of need

Real-world data contains **aleatoric uncertainty** — irreducible noise caused by imperfect measurements or incomplete knowledge of the data-generating process. Mean variance estimation (MVE) networks can learn this type of uncertainty but require ad-hoc regularization strategies to avoid overfitting and are unable to predict epistemic uncertainty (model uncertainty). Conversely, Bayesian neural networks predict epistemic uncertainty but are notoriously difficult to train due to the approximate nature of Bayesian inference. VeBNN introduces a **cooperative training strategy** between:

- a **Variance estimation network** (aleatoric uncertainty)
- a **Bayesian neural network** (epistemic uncertainty)

They iteratively refine each other, resulting in:

- disentangled **aleatoric & epistemic** uncertainty
- improved predictive accuracy
- stable training without ad-hoc tricks

> A visualization of the VeBNN training procedure is given as follows:


<div align="center">
    <img src="docs/logo/illustration.png" alt="VeBNN" width="800"/>
</div>

---

**Authorship**:
- This repo is developed [Jiaxiang Yi](https://scholar.google.com/citations?user=LM6O83QAAAAJ&hl=en), a PhD candidate of Delft University of Technology, based on his research context.


## Getting started

**Installation**

(1). git clone the repo to your local machine

```
https://github.com/bessagroup/VeBNN.git
```

(2). go to the local folder where you cloned the repo, and pip install it with editable mode

```
pip install --editable .
```


(3). install requirements
```
pip install -r requirements.txt
```



## Citation

If you use `VeBNN` in your research, please cite the ICML 2026 paper:

```bibtex
@InProceedings{pmlr-v306-yi26a,
  title     = {Cooperative Variance Estimation and {B}ayesian Neural Networks for Disentangling Aleatoric and Epistemic Uncertainties},
  author    = {Yi, Jiaxiang and Bessa, Miguel Anibal},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {148736--148773},
  year      = {2026},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v306/yi26a.html}
}
```

## Community Support

If you find any **issues, bugs or problems** with this package, please use the [GitHub issue tracker](https://github.com/bessagroup/VeBNN/issues) to report them.

## License

Copyright (c) 2025, Jiaxiang Yi

All rights reserved.

This project is licensed under the BSD 3-Clause License. See [LICENSE](https://github.com/bessagroup/VeBNN/blob/main/LICENSE) for the full license text.

