# Training data sources

Follow a dataset link to download the data or request access. The columns show the exact `dataset` keys in each [training config](../configs). A dash means the stage has no entry for that source.

The [Gibson example](training.md#data-preparation) shows how to build a training manifest. For other sources, prepare the views listed below in the same [scene format](scenes.md). The original scene lists and splits are outside this release.

## Panoramas

ERP means equirectangular panorama. Each `_ring` entry uses perspective views projected from the same panorama, with a shared camera center and different viewing directions. The linked scene assets may require rendering before training.

| Source and training views | [Geometry](../configs/geometry.yaml) | [3DGS](../configs/gaussians.yaml) | [Generation](../configs/generator.yaml) |
| --- | --- | --- | --- |
| [Matterport3D](https://niessner.github.io/Matterport/)<br>Room panoramas with depth rendered from the scan mesh. | `matterport_pano`<br>`matterport_pano_ring` | `matterport_pano`<br>`matterport_pano_ring` | `matterport3d` |
| [Realsee3D](https://dataset.realsee.ai/) · real<br>Captured panoramas with LiDAR depth. | `realsee_real_pano`<br>`realsee_real_pano_ring` | `realsee_real_pano` | `realsee_real` |
| [Realsee3D](https://dataset.realsee.ai/) · synthetic<br>Rendered RGB-D panoramas. | `realsee_synthetic_pano`<br>`realsee_synthetic_pano_ring` | `realsee_synthetic_pano`<br>`realsee_synthetic_pano_ring` | `realsee_synthetic` |
| [Gibson](https://github.com/StanfordVL/GibsonEnv/blob/master/gibson/data/README.md) · Tiny<br>RGB, mist depth and poses. | `gibson_tiny_pano`<br>`gibson_tiny_pano_ring` | `gibson_tiny_pano`<br>`gibson_tiny_pano_ring` | `gibson_tiny` |
| [Gibson](https://github.com/StanfordVL/GibsonEnv/blob/master/gibson/data/README.md) · Medium<br>RGB, mist depth and poses. | `gibson_medium_pano`<br>`gibson_medium_pano_ring` | `gibson_medium_pano`<br>`gibson_medium_pano_ring` | `gibson_medium` |
| [Gibson](https://github.com/StanfordVL/GibsonEnv/blob/master/gibson/data/README.md) · Full<br>RGB, mist depth and poses. | `gibson_full_pano`<br>`gibson_full_pano_ring` | `gibson_full_pano`<br>`gibson_full_pano_ring` | `gibson_full` |
| [Gibson](https://github.com/StanfordVL/GibsonEnv/blob/master/gibson/data/README.md) · Full+<br>RGB, mist depth and poses. | `gibson_fullplus_pano`<br>`gibson_fullplus_pano_ring` | `gibson_fullplus_pano`<br>`gibson_fullplus_pano_ring` | `gibson_fullplus` |
| [Stanford 2D-3D-S](https://github.com/alexsax/2D-3D-Semantics)<br>Indoor RGB-D panoramas and poses. | `stanford2d3ds_pano`<br>`stanford2d3ds_pano_ring` | — | `stanford2d3ds` |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) · Panocam<br>Laser scanner panoramas resampled to an ERP grid. | `scannetpp_panocam`<br>`scannetpp_panocam_ring` | `scannetpp_panocam`<br>`scannetpp_panocam_ring` | `scannetpp_panocam` |
| [3D-FRONT](https://arxiv.org/abs/2011.09127)<br>Room trajectories rendered from [MIDI-3D scene assets](https://huggingface.co/datasets/huanngzh/3D-Front). | `threedfront_pano`<br>`threedfront_pano_ring` | `threedfront_pano`<br>`threedfront_pano_ring` | — |
| [InternScenes](https://huggingface.co/datasets/InternRobotics/InternScenes)<br>Indoor RGB and range panoramas rendered in Isaac Sim. | `internscenes_pano`<br>`internscenes_pano_ring` | `internscenes_pano` | — |
| [OmniRooms](https://huggingface.co/datasets/Insta360-Research/OmniRooms)<br>Synthetic room panoramas, depth and camera locations. | `omnirooms_pano`<br>`omnirooms_pano_ring` | `omnirooms_pano` | — |
| [InteriorGS](https://huggingface.co/datasets/spatialverse/InteriorGS)<br>RGB-D panoramas rendered from 3D Gaussian scenes. | — | `interiorgs_pano`<br>`interiorgs_pano_ring` | `interiorgs` |
| [HABI-12K](https://huggingface.co/datasets/Inception3D/HABI-12K)<br>Posed RGB-D panoramas along indoor trajectories. | `habi_pano`<br>`habi_pano_ring` | `habi_pano`<br>`habi_pano_ring` | `habi` |
| [Aria Synthetic Environments](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset/ase_download_dataset) · ASE<br>Panoramas rendered along scene trajectories with Blender Cycles. | `ase_pano`<br>`ase_pano_ring` | `ase_pano`<br>`ase_pano_ring` | — |
| [CM-EVS](https://huggingface.co/datasets/CM-EVS-Dataset/cmevs-erp-eval)<br>RGB-D panoramas and poses from the `blender_indoor` subset. | `cmevs_pano`<br>`cmevs_pano_ring` | `cmevs_pano`<br>`cmevs_pano_ring` | — |
| [HM3D-MVL](https://github.com/EnriqueSolarte/multiview-datasets)<br>Habitat-Sim panoramas rendered from [HM3D](https://github.com/matterport/habitat-matterport-3dresearch) rooms. | — | `hm3d_mvl` | — |

## Perspective images

Keys ending in `_cut3r` use [CUT3R preprocessing](https://github.com/CUT3R/CUT3R/blob/main/docs/preprocess.md). Keys ending in `_wai` and all perspective sources in the generation column use [MapAnything’s WAI format](https://github.com/facebookresearch/map-anything/blob/main/data_processing/README.md).

| Source and training views | [Geometry](../configs/geometry.yaml) | [3DGS](../configs/gaussians.yaml) | [Generation](../configs/generator.yaml) |
| --- | --- | --- | --- |
| [Hypersim](https://github.com/apple-aiml-research/ml-hypersim)<br>Photorealistic indoor renders. | `hypersim_cut3r` | `hypersim_cut3r` | — |
| [ScanNet](https://github.com/ScanNet/ScanNet)<br>Indoor RGB-D video sequences. | `scannet_cut3r` | `scannet_cut3r` | — |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/)<br>Posed perspective images. Generation uses v2. | `scannetpp_cut3r` | — | `wai_scannetppv2` |
| [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes)<br>Mobile RGB-D room scans. | `arkitscenes_cut3r` | `arkitscenes_cut3r` | — |
| [BlendedMVS](https://github.com/YoYo000/BlendedMVS)<br>Multi-view images blended with mesh renders. | `blendedmvs_cut3r` | — | `blendedmvs` |
| [MegaDepth](https://research.cs.cornell.edu/megadepth/)<br>Internet photos with reconstructed depth. | `megadepth_cut3r` | — | `megadepth` |
| [MVS-Synth](https://phuang17.github.io/DeepMVS/mvs-synth.html)<br>Synthetic multi-view street scenes. | `mvs_synth_cut3r` | — | `mvs_synth` |
| [Mapillary Planet Scale Depth & Reconstructions](https://www.mapillary.com/dataset/depth) · MPSD<br>Street imagery, depth and reconstructions. | `mpsd_wai` | — | `wai_mpsd` |
| [TartanAir](https://tartanair.org/)<br>Simulated camera trajectories. | `tartanair_cut3r` | — | — |
| [TartanAir v2 Wide Baseline](https://huggingface.co/datasets/infinity1096/TA-WB-MapAnything)<br>Wide-baseline subset prepared for [MapAnything](https://github.com/facebookresearch/map-anything/blob/main/data_processing/wai_processing/download_scripts/README.md). | `tav2_wb_wai` | — | `wai_tav2_wb` |
| [WildRGB-D](https://wildrgbd.github.io/)<br>Object-centric RGB-D videos. | `wild_rgbd_cut3r` | — | — |
| [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)<br>Simulated driving sequences. | `vkitti_cut3r` | — | — |
| [CO3D](https://github.com/facebookresearch/co3d)<br>Multi-view videos of everyday objects. | `co3d_cut3r` | — | — |
| [Spring](https://spring-benchmark.org/download)<br>Rendered stereo video sequences. | `spring_cut3r` | — | — |
| [BEDLAM](https://bedlam.is.tue.mpg.de/)<br>Synthetic videos of people in motion. | `bedlam_cut3r` | — | — |
| [DL3DV-10K](https://github.com/DL3DV-10K/Dataset)<br>Multi-view captures of real scenes. | — | — | `wai_dl3dv` |
| [Aria Synthetic Environments](https://facebookresearch.github.io/projectaria_tools/docs/open_datasets/aria_synthetic_environments_dataset/ase_download_dataset) · ASE<br>The [MapAnything converter](https://github.com/facebookresearch/map-anything/blob/main/data_processing/wai_processing/download_scripts/README.md) targets internal ASE v2. Public v1 may need conversion changes. | — | — | `wai_ase` |
| [UnrealStereo4K](https://huggingface.co/datasets/fabiotosi92/UnrealStereo4K)<br>Synthetic stereo pairs. | — | — | `wai_unrealstereo4k` |
