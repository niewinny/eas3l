//! Immutable source assets, shared by all occurrences and explicit exports.
use super::*;
use std::collections::BTreeMap;
use std::sync::Arc;
#[derive(Clone, Debug)]
pub struct GridAssetData {
    pub hash: u64,
    pub dims: [u32; 3],
    pub origin: Vec3,
    pub spacing: f64,
    pub samples: Arc<[f32]>,
    pub surface: SourceBounds,
}
#[derive(Clone, Debug)]
pub struct GridAsset {
    data: GridAssetData,
}
impl std::ops::Deref for GridAsset {
    type Target = GridAssetData;
    fn deref(&self) -> &GridAssetData {
        &self.data
    }
}
impl GridAsset {
    pub fn with_surface(&self, surface: SourceBounds) -> Result<Arc<Self>> {
        finite(surface.center)?;
        finite(surface.half_extents)?;
        if surface.half_extents.iter().any(|v| *v <= 0.0) {
            return Err(invalid(
                "grid source surface bounds must have positive half extents",
            ));
        }
        let mut data = self.data.clone();
        data.surface = surface;
        Ok(Arc::new(Self { data }))
    }
    pub fn new(
        hash: u64,
        dims: [u32; 3],
        origin: Vec3,
        spacing: f64,
        samples: Arc<[f32]>,
        surface: SourceBounds,
    ) -> Result<Self> {
        finite(origin)?;
        finite([spacing])?;
        finite(surface.center)?;
        finite(surface.half_extents)?;
        let size = dims
            .into_iter()
            .try_fold(1usize, |n, v| n.checked_mul(v as usize));
        if hash == 0
            || spacing <= 0.0
            || dims.iter().any(|&v| v < 2)
            || size != Some(samples.len())
            || samples.iter().any(|v| !v.is_finite())
            || surface.half_extents.iter().any(|&v| v <= 0.0)
        {
            return Err(invalid("invalid grid asset metadata or samples"));
        }
        Ok(Self {
            data: GridAssetData {
                hash,
                dims,
                origin,
                spacing,
                samples,
                surface,
            },
        })
    }
}
#[derive(Clone, Debug, Default)]
pub struct SourceAssets {
    grids: BTreeMap<String, Arc<GridAsset>>,
}
impl SourceAssets {
    pub fn new(grids: impl IntoIterator<Item = (String, Arc<GridAsset>)>) -> Result<Self> {
        let mut out = Self::default();
        let mut identities: BTreeMap<u64, Arc<GridAsset>> = BTreeMap::new();
        for (id, asset) in grids {
            if let Some(previous) = identities.get(&asset.hash) {
                if !Arc::ptr_eq(previous, &asset)
                    && (previous.dims != asset.dims
                        || previous.origin.map(f64::to_bits) != asset.origin.map(f64::to_bits)
                        || previous.spacing.to_bits() != asset.spacing.to_bits()
                        || previous.surface.center.map(f64::to_bits)
                            != asset.surface.center.map(f64::to_bits)
                        || previous.surface.half_extents.map(f64::to_bits)
                            != asset.surface.half_extents.map(f64::to_bits)
                        || previous.samples.len() != asset.samples.len()
                        || (!Arc::ptr_eq(&previous.samples, &asset.samples)
                            && previous
                                .samples
                                .iter()
                                .zip(asset.samples.iter())
                                .any(|(a, b)| a.to_bits() != b.to_bits())))
                {
                    return Err(ModelingError::new(
                        "ASSET_IDENTITY_CONFLICT",
                        "one grid hash addresses conflicting source assets",
                    ));
                }
            } else {
                identities.insert(asset.hash, asset.clone());
            }
            if id.trim().is_empty() || out.grids.insert(id, asset).is_some() {
                return Err(invalid("asset IDs must be nonempty and unique"));
            }
        }
        Ok(out)
    }
    pub fn grid(&self, id: &str) -> Result<&Arc<GridAsset>> {
        self.grids.get(id).ok_or_else(|| {
            ModelingError::new("MISSING_PAYLOAD", format!("missing source asset {id:?}"))
        })
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<GridAsset>)> {
        self.grids.iter().map(|(k, v)| (k.as_str(), v))
    }
}
