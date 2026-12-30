# Modified for GenFusion360. See licenses/DVLT.txt and licenses/DVLT-third-party.md.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from enum import Enum


class CameraModel(Enum):
    PINHOLE = 1
    EQUIRECTANGULAR = 2
