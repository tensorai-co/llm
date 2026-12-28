use nn::{AttentionOptions, DType, Linear, Pages, RmsNorm, Tensor, attention, rope};

use crate::decoder::{LayerCache, Mixer};

/// Attention to all earlier positions, with rotary position embeddings.
pub(crate) struct Attention {
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub output: Linear,
    /// For queries and keys, if the model normalizes them
    pub norms: Option<(RmsNorm, RmsNorm)>,
    pub frequencies: Tensor,
    pub heads: usize,
    /// Several query heads can share a key head.
    pub key_heads: usize,
    pub head_dim: usize,
    pub dtype: DType,
}

impl Mixer for Attention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let length = x.shape()[0];
        let split = |x: Tensor, heads| x.reshape([1, length, heads, self.head_dim]);

        let mut q = split(self.query.forward(x)?, self.heads)?;
        let mut k = split(self.key.forward(x)?, self.key_heads)?;
        let v = split(self.value.forward(x)?, self.key_heads)?.transpose(1, 2)?;
        if let Some((q_norm, k_norm)) = &self.norms {
            (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
        }
        let q = rope(&q.transpose(1, 2)?, pages.positions(), &self.frequencies)?;
        let k = rope(&k.transpose(1, 2)?, pages.positions(), &self.frequencies)?;

        cache.keys.index_copy(2, pages.slots(), &k)?;
        cache.values.index_copy(2, pages.slots(), &v)?;
        let options = AttentionOptions::new().causal(true).pages(pages.clone());
        let y = attention(&q, &cache.keys, &cache.values, &options)?;

        let y = y
            .transpose(1, 2)?
            .reshape([length, self.heads * self.head_dim])?;
        self.output.forward(&y)
    }

    fn cache(&self, positions: usize) -> nn::Result<LayerCache> {
        let shape = [1, self.key_heads, positions, self.head_dim];
        let device = self.frequencies.device();
        Ok(LayerCache {
            keys: Tensor::zeros(shape, self.dtype, device)?,
            values: Tensor::zeros(shape, self.dtype, device)?,
        })
    }
}
