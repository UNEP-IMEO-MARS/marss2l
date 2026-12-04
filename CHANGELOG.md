# Changelog

## [0.2.14](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.13...v0.2.14) (2026-12-04)


### Bug Fixes

* **docs:** cite the ES&T version of the MARS-S2L paper ([1d82b2d](https://github.com/UNEP-IMEO-MARS/marss2l/commit/1d82b2de0468d8d12b27e78ac9f6c4a0cb8d5ca7))
* **docs:** cite the ES&T version of the MARS-S2L paper ([5282b12](https://github.com/UNEP-IMEO-MARS/marss2l/commit/5282b129b833c3a06ea90b429461332d886fe9a3))

## [0.2.13](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.12...v0.2.13) (2026-10-07)


### Documentation

* **figures:** add the ROC panel to the top row of Figure 2 ([42b9313](https://github.com/UNEP-IMEO-MARS/marss2l/commit/42b9313bc86639c7df913a3bef4af70e0ae7db6e))

## [0.2.12](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.11...v0.2.12) (2026-10-01)


### Features

* **huggingface:** cache Hugging Face tables in the HF hub cache ([b19461d](https://github.com/UNEP-IMEO-MARS/marss2l/commit/b19461d95796b34b5ddda335f18c67df8af32378))


### Bug Fixes

* huggingface table cache, obtain_flux_rate_s2l89, transmittance clip switch ([8149787](https://github.com/UNEP-IMEO-MARS/marss2l/commit/8149787c51c33990a6d9b8f44c4669dbc14ad559))
* **huggingface:** open cached tables offline and with the filesystem's token and endpoint ([6fbd061](https://github.com/UNEP-IMEO-MARS/marss2l/commit/6fbd061f714315add255c25f79cb1803e382b049))
* **quantification:** obtain_flux_rate_s2l89 with ppb units and Sentinel-2 coefficients ([17d4f52](https://github.com/UNEP-IMEO-MARS/marss2l/commit/17d4f525c64ff422c30752e4a44a86aaa7638f14))
* **transmittance:** honour clip_values_retrieval=False ([fce7113](https://github.com/UNEP-IMEO-MARS/marss2l/commit/fce71130d02895fc198cc2bad6077c163c20b97f))

## [0.2.11](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.10...v0.2.11) (2026-10-01)


### Bug Fixes

* **deps:** add openpyxl, which reads the bundled Landsat SRF workbooks ([998538d](https://github.com/UNEP-IMEO-MARS/marss2l/commit/998538d1ab7ad2ba4a9e3750ba25af8e1e0acf77))
* **sentinel2:** bundle the Landsat SRF workbooks as package data #23  ([aa95afb](https://github.com/UNEP-IMEO-MARS/marss2l/commit/aa95afb2c3d50312d8499d7bd277e21b0c99630d))


## [0.2.10](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.9...v0.2.10) (2026-07-13)


### Bug Fixes

* remove internal references and add leak-prevention guardrails ([5800024](https://github.com/UNEP-IMEO-MARS/marss2l/commit/5800024014a8b59f02b1eac8f652d7bbd4d8382e))

## [0.2.9](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.8...v0.2.9) (2026-07-13)


### Bug Fixes

* fix bug in stats cloudSEN12 and added map of noise per region. ([82fabf1](https://github.com/UNEP-IMEO-MARS/marss2l/commit/82fabf1e8d9063e96a39c26cbfbca6fd84967c13))
* fix bug in stats cloudSEN12 and added map of noise per region. Use logscale for flux rates and concentrations ([7338228](https://github.com/UNEP-IMEO-MARS/marss2l/commit/7338228abaccd1b3a1144ce0864c98864efb6a11))

## [0.2.8](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.7...v0.2.8) (2026-06-30)


### Documentation

* fix docs notebooks to be consistent ([9064b85](https://github.com/UNEP-IMEO-MARS/marss2l/commit/9064b8537c466f1ff45f837e04a2e212379e9863))
* fix docs notebooks to be consistent ([5fc1564](https://github.com/UNEP-IMEO-MARS/marss2l/commit/5fc1564e9634e6f0072b33b1b26401e3635d0956))

## [0.2.7](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.6...v0.2.7) (2026-06-18)


### Features

* background-image selection, blob-aware training, GEE module split, loguru ([3df077c](https://github.com/UNEP-IMEO-MARS/marss2l/commit/3df077c2aeb41f7a80ac29f66bb269598615cc71))

## [0.2.6](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.5...v0.2.6) (2026-06-15)


### Features

* **config:** auto-load .env from cwd; add make test-integration target ([d1cb82f](https://github.com/UNEP-IMEO-MARS/marss2l/commit/d1cb82f473919c478ce978c939fb68acaec1016e))
* **config:** govern all credentials via environment variables ([060187c](https://github.com/UNEP-IMEO-MARS/marss2l/commit/060187c5fdad87155915e13e35ebb9d69cf0a303))
* **config:** govern all credentials via environment variables ([b2e9e3c](https://github.com/UNEP-IMEO-MARS/marss2l/commit/b2e9e3cd642010502870f3c4319179b0e33202c4))


### Bug Fixes

* **config:** address PR review on GEE creds and external-facing docs ([5649d00](https://github.com/UNEP-IMEO-MARS/marss2l/commit/5649d0047357f57c73ede99ce3e1b2cb14080129))
* **tests:** don't require an HF token; MARS-S2L dataset is public ([f6ed36e](https://github.com/UNEP-IMEO-MARS/marss2l/commit/f6ed36e7e222186f06bf13a09b3187f6686be9c9))

## [0.2.5](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.4...v0.2.5) (2026-06-09)


### Bug Fixes

* rebuild GeoTensor instead of assigning .values (georeader 2.0 compat) ([adbada5](https://github.com/UNEP-IMEO-MARS/marss2l/commit/adbada5a74b178ec1bc799408993f5eee331247b))

## [0.2.4](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.3...v0.2.4) (2026-04-27)


### Documentation

* updated notebook and added requirements to pyproject ([68a1956](https://github.com/UNEP-IMEO-MARS/marss2l/commit/68a19565a62a7fe8a69656b22f7b39f3d0e3de20))

## [0.2.3](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.2...v0.2.3) (2026-04-27)


### Documentation

* fix bug docs with pinned packages. Add link to docs in readme ([1be6b44](https://github.com/UNEP-IMEO-MARS/marss2l/commit/1be6b44ee7cbd035be51e61c0673c16fccbbab0a))

## [0.2.2](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.1...v0.2.2) (2026-04-27)


### Documentation

* updated docs notebooks ([674b0ed](https://github.com/UNEP-IMEO-MARS/marss2l/commit/674b0ed14d08373a01c5ec24160ddfc86685d913))

## [0.2.1](https://github.com/UNEP-IMEO-MARS/marss2l/compare/v0.2.0...v0.2.1) (2026-04-23)


### Features

* **ci,release:** externalize LUT from marshsi package and add notebook/release automation ([0adbac6](https://github.com/UNEP-IMEO-MARS/marss2l/commit/0adbac6be82590a378c9235e42027cf0eba16a68))


### Bug Fixes

* use valid semver version string 0.2.0 ([e9275e9](https://github.com/UNEP-IMEO-MARS/marss2l/commit/e9275e97b922014403f0e6ef2ec80a3e44d9a8a7))

## Changelog

All notable changes to this project will be documented in this file.
