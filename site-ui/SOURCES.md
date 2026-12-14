# Project page components

| Component | Listing | Source used for the local adaptation |
| --- | --- | --- |
| Compare by Manu Arora | [21st.dev](https://21st.dev/@manuarora700/components/compare) | [Aceternity UI registry](https://ui.aceternity.com/registry/compare.json) |
| Number Ticker by Dillion Verma | [21st.dev](https://21st.dev/@dillionverma/components/number-ticker) | [Magic UI registry](https://magicui.design/r/number-ticker.json) |
| Glowing Effect by Manu Arora | [21st.dev](https://21st.dev/@manuarora700/components/glowing-effect) | [Aceternity UI registry](https://ui.aceternity.com/registry/glowing-effect.json) |
| Animated Beam by Dillion Verma | [Magic UI](https://magicui.design/docs/components/animated-beam) | [Magic UI registry](https://magicui.design/r/animated-beam.json) |
| Segmented Tabs by Emirhan Albayrak | [21st.dev](https://21st.dev/@emiralbayrak038/components/segmented-tabs) | 21st CLI registry item 47859, reusable `SegmentedControl` |
| Performance Benchmark Card by Kavi Katiyar | [21st.dev](https://21st.dev/@kavikatiyar/components/performance-benchmark-card) | 21st CLI registry item 8570, two-decimal CIDEr-D and absolute CE deltas |

Compare uses the upstream Motion layers and clipping with pointer-captured dragging. Each viewer remembers the split for each image pair while the page is open. The site supplies scoped styles, a non-particle divider, accessible names and arrow-key controls. Number Ticker retains the upstream viewport trigger and spring. The page renders static final values when reduced motion is enabled.

Run `npm ci` and `npm run build` in `site-ui/` after editing. Commit the generated bundle and its notices under `docs/assets/` for GitHub Pages.
