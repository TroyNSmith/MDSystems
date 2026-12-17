# Logo

The files are in `docs/assets/`.

A cylindrical pore seen down its axis, holding a few diatomic molecules. The amber molecule is the analysed site.

| File | Use |
| --- | --- |
| `logo.svg`, `logo-dark.svg` | Square mark: docs navbar, landing-page hero and favicon (`logo` in `great-docs.yml`) |
| `lockup.svg`, `lockup-dark.svg` | Mark with the name: the README header |
| `social.png` | GitHub social preview, 1280 × 640; upload it under Settings › General › Social preview |

Colours, light / dark: wall `#1E3A8A` / `#93C5FD`, molecules `#0F766E` / `#2DD4BF`, site `#D97706` / `#FBBF24`. The name is JetBrains Mono Medium, converted to outlines so no font is needed.

Every file is written by `make_logo.py`. To change the logo, edit that script and run it with the font, which is not kept in the repo:

```sh
curl -sSLO https://github.com/JetBrains/JetBrainsMono/raw/master/fonts/ttf/JetBrainsMono-Medium.ttf
uv run docs/logo/make_logo.py JetBrainsMono-Medium.ttf docs/assets
```
