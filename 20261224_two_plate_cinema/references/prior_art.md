# Prior art: two stacked phase plates, image changes with relative rotation

Compiled 2026-12-24. Citation fields for the ten papers were checked against Crossref records. "Abstract" or "full text" states what was read. "Inferred" marks arithmetic done here, not a number printed in the source. N/A = not confirmed.

## Bottom line

- The core idea is not new. Rotating one of two stacked diffractive layers to select different holograms was published in 2022 (Wei et al.). Playing a holographic video that way was published in 2024 with simulated videos and simple measured ones (Fan et al.), and again in 2026 (Ma T. et al.).
- An animation from a pair of passive DOEs was fabricated and measured in 2017, with 26 frames, by sliding one plate rather than rotating it (Peng et al.).
- Do not claim: first two-plate movie, first rotation-multiplexed hologram pair, first animation by rotation, or a record frame count.
- Can be said if true of the project: an independent, open hobby implementation of a known principle, with its own film, design code and measured or simulated image quality.

## Frame and channel counts reported

| Work | Layers | What selects the image | Count | Status |
|---|---|---|---|---|
| Fan et al. 2024 | 2 | Rotation only | Up to about 100 images | Simulated; full text. The abstract says "over hundreds" |
| Fan et al. 2024 | 2 | Rotation only | 36 and 40 video frames (10 and 9 degree steps) | Simulated; full text |
| Fan et al. 2024 | 2 | Rotation only | Steps of 12, 18 and 30 degrees; 30, 20 and 12 positions per turn (inferred; frame counts N/A) | Measured; full text |
| Ma T. et al. 2026 | 2 | Rotation only | 24 angles (15 degree steps) | Simulated; full text |
| Ma T. et al. 2026 | 2 | 24 angles x 3 wavelengths x 4 polarization channels | 288 | Simulated; full text |
| Peng et al. 2017 | 2 | Translation, no rotation | 26 frames | Measured; full text |
| Feng et al. 2026 | 3 | Rotation only (two layers, 4 angles each) | 16 | Simulated; preprint full text |
| Feng et al. 2026 | 3 | Permutation, translation and rotation | 144 | Measured; preprint full text |
| Feng et al. 2026 | 3 | Permutation, translation and rotation | 576 | Simulated; preprint full text |

Largest rotation-only count found for two plates: about 100 images, simulated (Fan et al. 2024). The same paper also states a 5 degree step for a simulated video, which would be 72 positions per turn (inferred; that frame count is not stated).

## Rotation or motion of stacked plates selects different images

### 1. Peng et al. 2017, mix-and-match holography

Yifan Peng, Xiong Dun, Qilin Sun, Wolfgang Heidrich. "Mix-and-match holography." ACM Transactions on Graphics 36(6), Article 191, 1-12 (2017). Online 2017-11-20. <https://doi.org/10.1145/3130800.3130839>

- Shown (full text, author-hosted PDF): several target holograms are factorized into pairs of phase-only DOEs in contact and decoded by pairing or shifting the plates. Includes a measured projection of a 26-frame animation; the bottom plate is twice the width of the top one.
- Rotation: not used. The paper names rotation as an available degree of freedom and says "in this work we make no use of the rotational degree of freedom". It does analyze small rotation as an alignment error.

### 2. Georgi et al. 2021, optical secret sharing

Philip Georgi, Qunshuo Wei, Basudeb Sain, Christian Schlickriede, Yongtian Wang, Lingling Huang, Thomas Zentgraf. "Optical secret sharing with cascaded metasurface holography." Science Advances 7(16), eabf9718 (2021). 2021-04-16. <https://doi.org/10.1126/sciadv.abf9718>

- Shown (full text): two stacked metasurface holograms each give their own image and jointly reconstruct a further one. Two relative positions, five pixels apart, give two different joint images. The joint image breaks down when the shift exceeds the 5 um pixel.
- Rotation: no rotational multiplexing found in the text; the selecting motion is translation.

### 3. Wei et al. 2022, rotational multiplexing (closest in concept)

Qunshuo Wei, Lingling Huang, Ruizhe Zhao, Guangzhou Geng, Junjie Li, Xiaowei Li, Yongtian Wang. "Rotational Multiplexing Method Based on Cascaded Metasurface Holography." Advanced Optical Materials 10(8), 2102166 (2022). Online 2022-02-26. <https://doi.org/10.1002/adom.202102166>

- Shown (abstract): in-plane rotation between two cascaded metasurfaces is used as a design degree of freedom. Phase profiles come from iterative gradient optimization, and both single-layer and rotation-dependent cascaded holograms are reconstructed in the far field. The abstract names dynamic display as an application.
- Rotation: it is the multiplexing variable. Number of angles and images: N/A (full text not open).

### 4. Jia et al. 2023, reconfigurable terahertz holograms

Wei Jia, Dajun Lin, Berardi Sensale-Rodriguez. "Machine Learning Enables Multi-Degree-of-Freedom Reconfigurable Terahertz Holograms with Cascaded Diffractive Optical Elements." Advanced Optical Materials 11(7), 2202538 (2023). Online 2023-02-09. <https://doi.org/10.1002/adom.202202538>

- Shown (abstract): 3D-printed cascaded DOEs whose terahertz hologram changes with the number, spacing, rotational alignment or order of the elements, in simulation and measurement.
- Rotation: one of four ways to switch the image. Number of angles: N/A.

### 5. Fan et al. 2024, twisted diffractive neural network (closest in result)

Zhixiang Fan, Chao Qian, Yuetian Jia, Yiming Feng, Haoliang Qian, Er-Ping Li, Romain Fleury, Hongsheng Chen. "Holographic multiplexing metasurface with twisted diffractive neural network." Nature Communications 15(1), 9416 (2024). 2024-10-31. <https://doi.org/10.1038/s41467-024-53749-6>

- Shown (full text): a rotatable two-layer "meta-disk" stores images by twist angle and plays them as holographic video when turned. Simulated videos use 36 and 40 frames, and storage is evaluated up to about 100 images. The fabricated pair (640 um square, 512 x 512 elements per layer) showed simpler content, a moving focus and lunar phases, at 12, 18 and 30 degree steps.
- Rotation: it is the playback mechanism. The layers are separated (1000 um in the simulated video design), and the image is formed at a designated output plane, so it is not described as a far-field image.

### 6. Ma T. et al. 2026, holographic video from a rotating doublet

Ting Ma, Xianjin Liu, Qiwen Bao, Bolun Zhang, Jun-Jun Xiao. "Spectropolarimetric Holographic Multiplexing Metasurface With Super-High Capacity Empowered by Mechanical Rotation." Nanophotonics 15(9), e70117 (2026). 2026-05-05. <https://doi.org/10.1002/nap2.70117>. Preprint 2025-11-16: <https://arxiv.org/abs/2511.12440>

- Shown (full text of the preprint; published version searched for key passages): one layer of a two-layer metasurface turns through 24 angles to play a "Countdown" animation, with a second sequence in the other polarization. Adding 3 wavelengths and 4 polarization channels gives 288 images and four color videos. Average SSIM is 0.72 and optical efficiency 1.93% for the 288-image design. The results are simulated; no fabricated device was found in the text.
- Rotation: it selects the frame. The output plane is 230 um behind the second layer, not the far field.

### 7. Feng et al. 2026, diffractive magic cube network

Peijie Feng, Fubei Liu, Yuanfeng Liu, Mingzhe Chong, Zongkun Zhang, Qian Zhao, Junjie Li, Ruhao Pan, Zhongwang Wang, Jingbo Sun, Ji Zhou, Yunhua Tan. "Diffractive magic cube network with super-high capacity enabled by mechanical reconfiguration." Nature Communications 17(1), 1605 (2026). 2026-01-11. <https://doi.org/10.1038/s41467-026-68310-w>. Preprint 2024-12-30: <https://arxiv.org/abs/2412.20693>

- Shown (full text of the preprint): three phase-only DOEs at 532 nm give 144 measured holograms by combining layer order, spacing and rotation.
- Rotation: the second and third layers each take four angles (0, 90, 180, 270 degrees).
- Capacity: this is the most useful scaling study found. In simulation, image quality falls as channels are added, 576 channels reach a mean PSNR of 16.5 dB, and each extra 100 pixels of layer width adds about 44 channels at a mean PSNR of 23 dB with a fixed 200 pixel image. The preprint says the ultimate limit of this type of mechanism "remains to be explored".

### 8. Ma G. et al. 2024, rotation-multiplexed diffractive processor

Guangdong Ma, Xilin Yang, Bijie Bai, Jingxi Li, Yuhang Li, Tianyi Gan, Che-Yung Shen, Yijie Zhang, Yuzhu Li, Cagatay Isil, Mona Jarrahi, Aydogan Ozcan. "Multiplexed All-Optical Permutation Operations Using a Reconfigurable Diffractive Optical Network." Laser & Photonics Reviews 18(11), 2400238 (2024). Online 2024-07-04. <https://doi.org/10.1002/lpor.202400238>

- Shown (abstract): 256 permutation matrices approximated with 4 rotatable layers, each with four orientations, plus a terahertz experiment with 3D-printed layers.
- Rotation: each combination of layer orientations is a separate state. The states select optical operations, not film frames.

## Rotating DOE pairs with a continuously tuned function

### 9. Bernet and Ritsch-Marte 2008, moire DOEs

Stefan Bernet, Monika Ritsch-Marte. "Adjustable refractive power from diffractive moire elements." Applied Optics 47(21), 3722 (2008). Online 2008-07-11. <https://doi.org/10.1364/AO.47.003722>

- Shown (abstract): cascaded DOEs form a combined element whose optical power is adjusted continuously by mutual rotation. Axicons and spiral phase plates can be made the same way.
- Rotation: it tunes one parameter of a lens-like element; it does not switch between unrelated images.

### 10. Bernet 2021, tutorial

S. Bernet. "Combined diffractive optical elements with adjustable optical properties controlled by a relative rotation: tutorial." Journal of the Optical Society of America A 38(10), 1521 (2021). Online 2021-09-23. <https://doi.org/10.1364/JOSAA.432558>

- Shown (abstract): reviews adjacent DOE pairs controlled by translation or rotation (lenses, axicons, vortex plates, aberration correction) and discusses limits of tuning range and diffraction efficiency.
- Rotation: the central control. Good general reference for the mechanics and optics of a rotating pair.

## Capacity limits

No paper was found that derives a fundamental limit on the number of independent images for two rotating phase plates. What was found is empirical: Fan et al. 2024 (quality against number of images, layer size and layer count) and Feng et al. 2026 (quality against channel count and layer width). This was a short search, so absence here is not proof that no such paper exists.

## Animation history

- Phenakistiscope. Joseph Plateau and Simon Stampfer, independently, around December 1832; Plateau's published letter is dated 1833-01-20. Source read: <https://en.wikipedia.org/wiki/Phenakistiscope> (secondary). It cites Correspondance mathematique et physique, vol. 7, p. 365 and gives the year as 1832, which conflicts with the letter date. Original not checked: volume, page and year N/A. Rotation of a disc steps through the frames of a loop, the same playback idea as here.
- Muybridge, Eadweard. Animal Locomotion, plate 626, 1887, collotype, image 24 x 31 cm. Confirmed in the Wellcome Collection catalogue, ref. 28218i, marked public domain: <https://wellcomecollection.org/works/mqamqzfj>. The title "Gallop; thoroughbred bay mare, Annie G." appeared in search listings for the Eastman Museum and the National Gallery of Art; those pages refused automated access, so it was not read there. Number of frames on the plate: N/A. No rotating optics; relevant only as film source material.

## Search limits

- Time-boxed web search on 2026-12-24, English only, ten papers maximum. Patents, commercial laser toys and conference demos were not searched systematically.
- Supplementary files were not read, so frame counts given only there are missing.
