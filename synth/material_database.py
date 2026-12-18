# XSpecCorr - Synthetic Cross-Spectral Correspondence Dataset
# Copyright (c) 2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
# Project contact: Eric L. Wisotzky
# Fraunhofer Heinrich Hertz Institute HHI, Berlin, Germany
#
# Licensed under the Software Copyright License for Academic Use of
# XSpecCorr, Version 2.0. See LICENSE in the repository root.

"""
USGS spectral database wrapper for loading and filtering materials.

Supports balanced sampling across chapter groups.
"""

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set, Tuple, Dict

import numpy as np

from spectral_camera import CameraPair, SpectralMaterial
import spectral as spy


# Chapters included in balanced sampling.

BALANCED_CHAPTERS = [
    "ChapterA_ArtificialMaterials",
    "ChapterC_Coatings",
    "ChapterL_Liquids",
    "ChapterM_Minerals",
    "ChapterO_OrganicCompounds",
    "ChapterS_SoilsAndMixtures",
    "ChapterV_Vegetation",
]

# Chapters sampled together to avoid overrepresenting very small categories.
BALANCED_CHAPTER_GROUPS = {
    "ChapterA_ArtificialMaterials + ChapterC_Coatings": [
        "ChapterA_ArtificialMaterials",
        "ChapterC_Coatings",
    ],
    "ChapterM_Minerals + ChapterS_SoilsAndMixtures": [
        "ChapterM_Minerals",
        "ChapterS_SoilsAndMixtures",
    ],
    "ChapterV_Vegetation + ChapterL_Liquids": [
        "ChapterV_Vegetation",
        "ChapterL_Liquids",
    ],
    "ChapterO_OrganicCompounds": [
        "ChapterO_OrganicCompounds",
    ],
}

CHAPTER_TO_BALANCED_GROUP = {
    chapter: group_name
    for group_name, chapters in BALANCED_CHAPTER_GROUPS.items()
    for chapter in chapters
}


@dataclass
class MaterialDatabaseConfig:
    """Configuration for the material database."""
    db_path: str = "./usgs.db"
    raw_folder: Optional[str] = None
    # Chapters to include (None = all, or use BALANCED_CHAPTERS for balanced sampling)
    chapters: Optional[List[str]] = None
    # Minimum coverage fraction for material filtering
    min_coverage_frac: float = 0.8
    # Whether to cache materials in memory
    cache_materials: bool = True
    # Use balanced sampling across chapters
    balanced_sampling: bool = True


class MaterialDatabase:
    """
    Wrapper for USGS spectral database.

    Provides methods to load materials and filter them by wavelength coverage.
    Supports balanced sampling across material chapter groups.
    """

    _db_init_locks: Dict[str, threading.Lock] = {}
    _db_init_locks_guard = threading.Lock()

    def __init__(self, config: MaterialDatabaseConfig):
        self.config = config
        self._db = None
        self._material_cache: Dict[str, SpectralMaterial] = {}
        self._sample_ids: Optional[List[Tuple[str, str, str]]] = None  # (id, desc, chapter)
        self._samples_by_chapter: Optional[Dict[str, List[Tuple[str, str]]]] = None
        self._samples_by_group: Optional[Dict[str, List[Tuple[str, str, str]]]] = None

    @classmethod
    def _get_db_init_lock(cls, db_path: str) -> threading.Lock:
        with cls._db_init_locks_guard:
            lock = cls._db_init_locks.get(db_path)
            if lock is None:
                lock = threading.Lock()
                cls._db_init_locks[db_path] = lock
            return lock

    def _ensure_db(self):
        """Ensure database is loaded."""
        if self._db is not None:
            return

        db_path = self.config.db_path
        raw_folder = self.config.raw_folder
        db_init_lock = self._get_db_init_lock(db_path)

        with db_init_lock:
            if self._db is not None:
                return

            if os.path.exists(db_path):
                self._db = spy.USGSDatabase(db_path)
            elif raw_folder and os.path.isdir(raw_folder):
                print(f"Creating USGS database from {raw_folder}...")
                self._db = spy.USGSDatabase.create(db_path, raw_folder)
            else:
                raise FileNotFoundError(
                    f"Database {db_path} not found and raw_folder not provided."
                )

    def _get_chapters_to_use(self) -> List[str]:
        """Get the list of chapters to query."""
        if self.config.chapters:
            return self.config.chapters
        elif self.config.balanced_sampling:
            return BALANCED_CHAPTERS
        else:
            return []  # Empty means all chapters

    def _load_sample_ids(self) -> None:
        """Load sample IDs organized by chapter and balanced sampling group."""
        if self._sample_ids is not None:
            return

        self._ensure_db()

        chapters = self._get_chapters_to_use()

        if chapters:
            chapter_list = ", ".join(f"'{c}'" for c in chapters)
            query = (
                f"SELECT SampleID, Description, Chapter FROM Samples "
                f"WHERE Chapter IN ({chapter_list}) AND LibName = 'splib07a'"
            )
        else:
            query = "SELECT SampleID, Description, Chapter FROM Samples"

        cursor = self._db.query(query)

        self._sample_ids = []
        self._samples_by_chapter = {}
        self._samples_by_group = {}

        for row in cursor:
            sample_id, description, chapter = row[0], row[1], row[2]
            self._sample_ids.append((sample_id, description, chapter))

            if chapter not in self._samples_by_chapter:
                self._samples_by_chapter[chapter] = []
            self._samples_by_chapter[chapter].append((sample_id, description))

            group_name = CHAPTER_TO_BALANCED_GROUP.get(chapter, chapter)
            if group_name not in self._samples_by_group:
                self._samples_by_group[group_name] = []
            self._samples_by_group[group_name].append((sample_id, description, chapter))

    def _get_sample_ids(self) -> List[Tuple[str, str, str]]:
        """Get list of (sample_id, description, chapter) tuples."""
        self._load_sample_ids()
        return self._sample_ids

    def _validate_spectrum(
        self,
        wavelengths: np.ndarray,
        reflectances: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Validate and crop spectrum to remove invalid bands.

        Returns (None, None) if spectrum is invalid.
        """
        if len(wavelengths) == 0 or len(reflectances) == 0:
            return None, None

        wavelengths = np.asarray(wavelengths)
        reflectances = np.asarray(reflectances)

        # Check for invalid bands (negative values)
        valid_mask = reflectances >= 0
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) == 0:
            return None, None

        first_valid = valid_indices[0]
        last_valid = valid_indices[-1]

        # Check for invalid values between first and last valid
        if not np.all(valid_mask[first_valid:last_valid + 1]):
            return None, None

        # Crop to valid range
        wavelengths = wavelengths[first_valid:last_valid + 1]
        reflectances = reflectances[first_valid:last_valid + 1]

        return wavelengths, reflectances

    def load_material(
        self,
        sample_id: str,
        description: str = "",
        chapter: str = "",
    ) -> Optional[SpectralMaterial]:
        """
        Load a material from the database.

        Args:
            sample_id: Sample identifier
            description: Sample description (optional, for caching)
            chapter: Chapter name (optional)

        Returns:
            SpectralMaterial or None if loading fails
        """
        # Check cache
        if self.config.cache_materials and sample_id in self._material_cache:
            return self._material_cache[sample_id]

        self._ensure_db()

        try:
            wavelengths, reflectances = self._db.get_spectrum(sample_id)

            if wavelengths is None or reflectances is None:
                return None

            # Validate and crop
            wavelengths, reflectances = self._validate_spectrum(
                wavelengths, reflectances
            )

            if wavelengths is None:
                return None

            # Convert wavelengths from micrometers to nanometers if needed
            # USGS data is typically in micrometers
            if np.max(wavelengths) < 100:  # Likely in micrometers
                wavelengths = wavelengths * 1000

            material = SpectralMaterial(
                sample_id=sample_id,
                description=description,
                wavelengths_nm=wavelengths,
                reflectances=reflectances,
                chapter=chapter,
            )

            # Cache if enabled
            if self.config.cache_materials:
                self._material_cache[sample_id] = material

            return material

        except Exception as e:
            print(f"Warning: Could not load material {sample_id}: {e}")
            return None

    def get_materials_for_camera_pair(
        self,
        camera_pair: CameraPair,
        max_materials: Optional[int] = None,
    ) -> List[SpectralMaterial]:
        """
        Get all materials that cover both cameras in the pair.

        Args:
            camera_pair: CameraPair with initialized cameras
            max_materials: Maximum number of materials to return (None = all)

        Returns:
            List of SpectralMaterial objects that cover both camera ranges
        """
        valid_materials: List[SpectralMaterial] = []

        for sample_id, description, chapter in self._get_sample_ids():
            material = self.load_material(sample_id, description, chapter)

            if material is None:
                continue

            if camera_pair.material_covers_both(
                material,
                self.config.min_coverage_frac,
            ):
                valid_materials.append(material)

                if max_materials and len(valid_materials) >= max_materials:
                    break

        return valid_materials

    def get_materials_by_chapter_for_camera_pair(
        self,
        camera_pair: CameraPair,
    ) -> Dict[str, List[SpectralMaterial]]:
        """
        Get materials organized by chapter that cover both cameras.

        Args:
            camera_pair: CameraPair with initialized cameras

        Returns:
            Dict mapping chapter names to lists of valid materials
        """
        self._load_sample_ids()

        materials_by_chapter: Dict[str, List[SpectralMaterial]] = {}

        for chapter, samples in self._samples_by_chapter.items():
            valid_materials = []
            for sample_id, description in samples:
                material = self.load_material(sample_id, description, chapter)
                if material is None:
                    continue
                if camera_pair.material_covers_both(
                    material,
                    self.config.min_coverage_frac,
                ):
                    valid_materials.append(material)

            if valid_materials:
                materials_by_chapter[chapter] = valid_materials

        return materials_by_chapter

    def sample_material_for_camera_pair(
        self,
        rng: np.random.Generator,
        camera_pair: CameraPair,
        exclude_ids: Optional[Set[str]] = None,
        max_attempts: int = 100,
    ) -> Optional[SpectralMaterial]:
        """
        Sample a random material that covers both cameras.

        If balanced_sampling is enabled, first selects a chapter group
        uniformly at random, then samples a material from that group.

        Args:
            rng: Random number generator
            camera_pair: CameraPair with initialized cameras
            exclude_ids: Set of sample IDs to exclude
            max_attempts: Maximum sampling attempts

        Returns:
            SpectralMaterial or None if no valid material found
        """
        self._load_sample_ids()
        exclude_ids = exclude_ids or set()

        if self.config.balanced_sampling and self._samples_by_group:
            return self._sample_material_balanced(
                rng, camera_pair, exclude_ids, max_attempts
            )
        else:
            return self._sample_material_uniform(
                rng, camera_pair, exclude_ids, max_attempts
            )

    def _sample_material_balanced(
        self,
        rng: np.random.Generator,
        camera_pair: CameraPair,
        exclude_ids: Set[str],
        max_attempts: int,
    ) -> Optional[SpectralMaterial]:
        """Sample with balanced chapter-group selection."""
        available_groups = list(self._samples_by_group.keys())
        assert len(available_groups) > 0

        for _ in range(max_attempts):
            # First, pick a sampling group uniformly at random.
            group_name = rng.choice(available_groups)
            samples = self._samples_by_group[group_name]

            if len(samples) == 0:
                continue

            # Then pick a sample from that group.
            idx = rng.integers(0, len(samples))
            sample_id, description, chapter = samples[idx]

            if sample_id in exclude_ids:
                continue

            material = self.load_material(sample_id, description, chapter)

            if material is None:
                continue

            if camera_pair.material_covers_both(
                material,
                self.config.min_coverage_frac,
            ):
                return material

        return None

    def _sample_material_uniform(
        self,
        rng: np.random.Generator,
        camera_pair: CameraPair,
        exclude_ids: Set[str],
        max_attempts: int,
    ) -> Optional[SpectralMaterial]:
        """Sample uniformly from all materials."""
        sample_ids = self._get_sample_ids()

        for _ in range(max_attempts):
            idx = rng.integers(0, len(sample_ids))
            sample_id, description, chapter = sample_ids[idx]

            if sample_id in exclude_ids:
                continue

            material = self.load_material(sample_id, description, chapter)

            if material is None:
                continue

            if camera_pair.material_covers_both(
                material,
                self.config.min_coverage_frac,
            ):
                return material

        return None

    def get_stats(self) -> dict:
        """Get database statistics."""
        self._ensure_db()
        self._load_sample_ids()

        total_samples = list(self._db.query("SELECT COUNT(*) FROM Samples"))[0][0]

        chapter_counts = {
            chapter: len(samples)
            for chapter, samples in self._samples_by_chapter.items()
        }
        group_counts = {
            group_name: len(samples)
            for group_name, samples in self._samples_by_group.items()
        }

        return {
            "total_samples": total_samples,
            "filtered_samples": len(self._sample_ids),
            "cached_materials": len(self._material_cache),
            "chapters": chapter_counts,
            "sampling_groups": group_counts,
        }
