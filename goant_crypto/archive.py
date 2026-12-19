from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .genome import Genome

@dataclass
class Elite:
    genome: Genome
    score: float
    record_id: int
    descriptor: np.ndarray

@dataclass
class Niche:
    center: np.ndarray
    count: int = 0
    elite: Elite | None = None
    birth_center: np.ndarray | None = None

    def __post_init__(self):
        self.center = np.asarray(self.center, float).copy()
        if self.birth_center is None:
            self.birth_center = self.center.copy()
        else:
            self.birth_center = np.asarray(self.birth_center, float).copy()

class MentalMap:
    """One-elite-per-niche QD archive with explicit geometry ablation switches."""
    def __init__(self, radius: float=0.65, k: int=4, *, allow_new: bool=True,
                 moving_centers: bool=False, rechart_enabled: bool=False, initial_centers: np.ndarray | None=None):
        self.radius = float(radius)
        self.k = int(k)
        self.allow_new = bool(allow_new)
        self.moving_centers = bool(moving_centers)
        self.rechart_enabled = bool(rechart_enabled)
        initial = [] if initial_centers is None else initial_centers
        self.niches = [Niche(np.asarray(c, float)) for c in initial]
        self.birth_count = len(self.niches)
        self.events: list[tuple[int, int, bool, bool]] = []
        self.out_of_bounds_count = 0
        self.current_center_outside_count = 0
        self.node_created_count = 0
        self.node_deleted_count = 0
        self.merge_split_refit_count = 0
        self.center_move_count = 0
        self.rechart_count = 0
        self.geometry_generation = 0
        self.rechart_skipped_count = 0
        self.rechart_elite_collisions = 0
        self.rechart_history: list[dict] = []
        self.quantization_errors: list[float] = []

    @staticmethod
    def farthest_sites(points: np.ndarray, count: int, seed: int) -> np.ndarray:
        x = np.asarray(points, float)
        if x.ndim != 2:
            raise ValueError("points must be a 2D array")
        x = x[np.isfinite(x).all(axis=1)]
        if len(x):
            x = np.unique(x, axis=0)
        dimension = x.shape[1]
        if not len(x) or count <= 0:
            return np.empty((0, dimension), float)
        if len(x) <= count:
            return x.copy()
        rng = np.random.default_rng(seed)
        chosen = [int(rng.integers(len(x)))]
        d = ((x - x[chosen[0]]) ** 2).sum(axis=1)
        while len(chosen) < count:
            nxt = int(np.argmax(d))
            chosen.append(nxt)
            d = np.minimum(d, ((x - x[nxt]) ** 2).sum(axis=1))
        return x[np.asarray(chosen)].copy()

    @staticmethod
    def adaptive_birth_sites(points: np.ndarray, radius: float) -> np.ndarray:
        """Apply the birth rule offline to a build-time, label-free descriptor cloud."""
        x = np.asarray(points, float)
        if x.ndim != 2:
            raise ValueError("points must be a 2D array")
        x = x[np.isfinite(x).all(axis=1)]
        sites: list[np.ndarray] = []
        for point in x:
            if not sites or min(float(np.linalg.norm(point - center)) for center in sites) > radius:
                sites.append(point.copy())
        return np.stack(sites) if sites else np.empty((0, x.shape[1]), float)

    def _distances(self, point: np.ndarray, *, birth: bool=False) -> np.ndarray:
        attr = "birth_center" if birth else "center"
        return np.asarray([np.linalg.norm(getattr(n, attr) - point) for n in self.niches])

    def note_candidate(self, point: np.ndarray) -> None:
        """Count geometric misses for every evaluated descriptor, even rejected ones."""
        point = np.asarray(point, float)
        if not np.isfinite(point).all() or not self.niches:
            if not self.niches and not self.allow_new:
                self.out_of_bounds_count += 1
            return
        current_dist = self._distances(point)
        self.quantization_errors.append(float(np.min(current_dist)))
        if float(np.min(current_dist)) > self.radius:
            self.current_center_outside_count += 1
            if not self.allow_new:
                self.out_of_bounds_count += 1

    def rechart(self, points: np.ndarray, seed: int, *, record_id: int | None=None) -> bool:
        """Redraw a fixed-capacity map from past descriptors, retaining its elites."""
        if not self.rechart_enabled:
            raise RuntimeError("rechart is only enabled for the rechart ablation")
        capacity=len(self.niches)
        cloud=np.asarray(points,float)
        unique_count=len(np.unique(cloud[np.isfinite(cloud).all(axis=1)],axis=0)) if cloud.ndim==2 else 0
        if capacity<=0 or unique_count<capacity:
            self.rechart_skipped_count+=1
            self.rechart_history.append({"record_id":record_id,"status":"skipped_insufficient_unique_descriptors",
                "capacity":capacity,"unique_past_descriptors":unique_count})
            return False
        centers=self.farthest_sites(cloud,capacity,seed)
        if len(centers)!=capacity:
            self.rechart_skipped_count+=1
            self.rechart_history.append({"record_id":record_id,"status":"skipped_capacity_mismatch",
                "capacity":capacity,"realized_centers":len(centers),"unique_past_descriptors":unique_count})
            return False
        old_centers=np.stack([n.center for n in self.niches])
        old_occupied=[n for n in self.niches if n.elite is not None]
        redrawn=[Niche(c) for c in centers]
        collisions=0
        for old in old_occupied:
            idx=int(np.argmin(np.linalg.norm(centers-old.elite.descriptor,axis=1)))
            target=redrawn[idx]
            target.count+=old.count
            if target.elite is None:
                target.elite=old.elite
            else:
                collisions+=1
                if old.elite.score>target.elite.score:
                    target.elite=old.elite
        self.niches=redrawn
        self.rechart_count+=1
        self.geometry_generation+=1
        self.merge_split_refit_count+=1
        self.rechart_elite_collisions+=collisions
        self.rechart_history.append({"record_id":record_id,"status":"redrawn","capacity":capacity,
            "unique_past_descriptors":unique_count,"occupied_before":len(old_occupied),
            "occupied_after":len(self.occupied),"elite_collisions":collisions,
            "center_shift_rms":float(np.sqrt(np.mean(np.sum((centers-old_centers)**2,axis=1))))})
        return True

    def update(self, point: np.ndarray, genome: Genome, score: float, record_id: int, *, count_geometry: bool=True) -> tuple[int | None, bool, bool]:
        point = np.asarray(point, float)
        if not np.isfinite(point).all():
            return None, False, False
        if not self.niches:
            if not self.allow_new:
                if count_geometry:
                    self.out_of_bounds_count += 1
                return None, False, False
            self.niches.append(Niche(point))
            idx, born = 0, True
            self.node_created_count += 1
        else:
            current_dist = self._distances(point)
            idx = int(np.argmin(current_dist))
            born = False
            outside_current = current_dist[idx] > self.radius
            if outside_current and count_geometry:
                self.current_center_outside_count += 1
            # Capacity is decided against birth coordinates independently of
            # current-centre membership, as required for the moving ablation.
            birth_dist = self._distances(point, birth=True)
            if self.allow_new and float(np.min(birth_dist)) > self.radius:
                idx = len(self.niches)
                self.niches.append(Niche(point))
                born = True
                self.node_created_count += 1
            elif not self.allow_new and outside_current:
                # Static controls never create nodes. The candidate is
                # recorded as out-of-bounds and admitted to its nearest cell.
                if count_geometry:
                    self.out_of_bounds_count += 1
        niche = self.niches[idx]
        niche.count += 1
        if self.moving_centers and not born:
            old = niche.center.copy()
            niche.center += (point - niche.center) / niche.count
            if not np.array_equal(old, niche.center):
                self.center_move_count += 1
        improved = niche.elite is None or score > niche.elite.score
        if improved:
            niche.elite = Elite(genome, float(score), record_id, point.copy())
        self.events.append((record_id, idx, born, improved))
        return idx, born, improved

    @property
    def occupied(self) -> list[int]:
        return [i for i, n in enumerate(self.niches) if n.elite is not None]

    def elites(self) -> list[tuple[int, Elite]]:
        return [(i, self.niches[i].elite) for i in self.occupied]

    def mutual_neighbor_pairs(self) -> list[tuple[int, int]]:
        ids = self.occupied
        if len(ids) < 2:
            return []
        c = np.stack([self.niches[i].center for i in ids])
        dist = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        np.fill_diagonal(dist, np.inf)
        k = min(self.k, len(ids) - 1)
        nearest = [set(np.argpartition(dist[i], k - 1)[:k].tolist()) for i in range(len(ids))]
        pairs = []
        for i in range(len(ids)):
            for j in nearest[i]:
                if i < j and i in nearest[j]:
                    pairs.append((ids[i], ids[j]))
        if not pairs:
            for i in range(len(ids)):
                j = int(np.argmin(dist[i]))
                if i < j:
                    pairs.append((ids[i], ids[j]))
                elif j < i and (j, i) not in pairs:
                    pairs.append((ids[j], ids[i]))
        return list(dict.fromkeys(pairs))

    def audit(self, initial_centers: np.ndarray) -> dict:
        initial = np.asarray(initial_centers, float)
        if len(initial):
            current = np.stack([n.center for n in self.niches[:len(initial)]]) if len(self.niches) >= len(initial) else np.empty((0, initial.shape[1]))
        else:
            current = np.empty((0, initial.shape[1] if initial.ndim == 2 else 0))
        drift = float(np.max(np.abs(current - initial))) if current.shape == initial.shape and len(initial) else float("inf") if len(initial) else 0.0
        fixed = (not self.moving_centers and not self.rechart_enabled and not self.allow_new and
                 len(self.niches) == len(initial) and drift == 0.0 and
                 self.node_created_count == 0 and self.node_deleted_count == 0 and
                 self.merge_split_refit_count == 0 and self.center_move_count == 0)
        return {
            "mode": "rechart" if self.rechart_enabled else "moving" if self.moving_centers else "frozen",
            "allow_new_niches": self.allow_new,
            "initial_sites": self.birth_count,
            "final_sites": len(self.niches),
            "occupied_niches": len(self.occupied),
            "qualified_coverage_count": len(self.occupied),
            "initial_center_max_abs_drift": drift,
            "fixed_center_invariant_holds": fixed,
            "moving_center_drift_observed": bool(self.moving_centers and self.center_move_count > 0),
            "out_of_bounds_candidates": self.out_of_bounds_count,
            "current_center_outside_candidates": self.current_center_outside_count,
            "nodes_created": self.node_created_count,
            "nodes_deleted": self.node_deleted_count,
            "merges_splits_refits": self.merge_split_refit_count,
            "center_move_events": self.center_move_count,
            "rechart_events": self.rechart_count,
            "geometry_generation": self.geometry_generation,
            "rechart_skipped_events": self.rechart_skipped_count,
            "rechart_elite_collisions": self.rechart_elite_collisions,
            "rechart_history": self.rechart_history,
            "quantization_error_mean": float(np.mean(self.quantization_errors)) if self.quantization_errors else None,
            "quantization_error_p90": float(np.quantile(self.quantization_errors,.90)) if self.quantization_errors else None,
            "mutual_knn_edge_count": len(self.mutual_neighbor_pairs()),
            "elites": sum(n.elite is not None for n in self.niches),
        }

class FlatPool:
    """Map-free greedy pool retaining unique admitted factors."""
    def __init__(self):
        self._elites: dict[str, Elite] = {}

    @property
    def occupied(self) -> list[int]:
        return list(range(len(self._elites)))

    def elites(self) -> list[tuple[int, Elite]]:
        return list(enumerate(sorted(self._elites.values(), key=lambda e: e.score, reverse=True)))

    def mutual_neighbor_pairs(self) -> list[tuple[int, int]]:
        return []

    def update(self, point: np.ndarray, genome: Genome, score: float, record_id: int) -> tuple[None, bool, bool]:
        old = self._elites.get(genome.key)
        improved = old is None or score > old.score
        if improved:
            self._elites[genome.key] = Elite(genome, float(score), record_id, np.asarray(point).copy())
        return None, old is None, improved

    def audit(self, initial_centers: np.ndarray | None = None) -> dict:
        return {"mode": "flat_greedy_pool", "initial_sites": 0, "final_sites": 0,
                "occupied_niches": None, "elites": len(self._elites),
                "fixed_center_invariant_holds": None,
                "parent_policy": "greedy global elites; connector samples two global parents"}
