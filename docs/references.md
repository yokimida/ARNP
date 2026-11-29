# Fuentes y relación con la implementación

- [PyTorch: instalación de versiones anteriores](https://pytorch.org/get-started/previous-versions/). Fuente oficial del paquete `torch==2.9.1` para Windows y CUDA 12.8 utilizado aquí.
- [Frémaux y Gerstner, 2016: Neuromodulated Spike-Timing-Dependent Plasticity, and Theory of Three-Factor Learning Rules](https://pmc.ncbi.nlm.nih.gov/articles/PMC4717313/). Marco conceptual de trazas de elegibilidad y un tercer factor modulador. Este proyecto implementa tasas vectoriales y una simplificación supervisada; no reproduce sus experimentos ni su dinámica de espigas.
- [Gerstner et al., 2018: Eligibility Traces and Plasticity on Behavioral Time Scales](https://pmc.ncbi.nlm.nih.gov/articles/PMC6079224/). Revisión de reglas de tres factores y alcance experimental. La persistencia programada de buffers en ARNP no valida las hipótesis biológicas discutidas en el artículo.

Las decisiones concretas, los coeficientes y la conectividad selectiva de este prototipo son hipótesis de ingeniería. No deben interpretarse como valores biológicos establecidos.
