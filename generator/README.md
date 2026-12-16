# matrixgen

Offline Python item generator and verifier for 3x3 Raven-style matrix reasoning problems.

## References

- Carpenter, P. A., Just, M. A., & Shell, P. (1990). What one intelligence test measures: A theoretical account of the processing in the Raven Progressive Matrices Test. *Psychological Review*, 97(3), 404-431.
- Embretson, S. E. (1998). A cognitive design system approach to generating valid tests: Application to abstract reasoning. *Psychological Methods*, 3(3), 380-396.
- Matzen, L. E., Benz, Z. O., Dixon, K. R., Posey, J., Carlile, J. C., & Krogstad, T. G. (2010). Recreating Raven's: Software for systematically generating large numbers of Raven-like matrix problems with normed properties. *Behavior Research Methods*, 42(2), 525-541.

## Development checks

```powershell
pytest generator/tests --cov=matrixgen
mypy --config-file generator/pyproject.toml generator/src generator/tests
ruff check --config generator/pyproject.toml generator/src generator/tests
```
