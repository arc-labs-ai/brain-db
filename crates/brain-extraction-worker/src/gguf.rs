use std::fs::File;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::gguf_file;
use candle_core::quantized::k_quants::{self, BlockQ8_0};
use candle_core::quantized::{GgmlDType, GgmlType, QStorage, QTensor, QuantizedType};
use candle_core::{CpuStorage, Result};
use half::f16;
use memmap2::Mmap;

pub struct QuantizedWeights {
    mapping: Arc<Mmap>,
    content: gguf_file::Content,
}

impl QuantizedWeights {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the model directory contains immutable checkpoint files.
        let mapping = Arc::new(unsafe { Mmap::map(&file)? });
        let content = gguf_file::Content::read(&mut Cursor::new(&mapping[..]))?;
        Ok(Self { mapping, content })
    }

    pub fn tensor(&self, name: &str) -> Result<QTensor> {
        let Some(info) = self.content.tensor_infos.get(name) else {
            candle_core::bail!("missing quantized weight {name}")
        };
        if info.ggml_dtype != GgmlDType::Q8_0 {
            candle_core::bail!("expected Q8_0 tensor {name}")
        }
        let offset = self
            .content
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| candle_core::Error::Msg("invalid tensor offset".into()))?;
        let size = info.shape.elem_count();
        if !size.is_multiple_of(BlockQ8_0::BLCK_SIZE) {
            candle_core::bail!("invalid Q8_0 tensor size");
        }
        let blocks = MappedBlocks::new(&self.mapping, offset, size / BlockQ8_0::BLCK_SIZE)?;
        QTensor::new(QStorage::Cpu(Box::new(blocks)), info.shape.clone())
    }
}

struct MappedBlocks {
    mapping: Arc<Mmap>,
    start: usize,
    count: usize,
}

impl MappedBlocks {
    fn new(mapping: &Arc<Mmap>, start: usize, count: usize) -> Result<Self> {
        let size = count
            .checked_mul(std::mem::size_of::<BlockQ8_0>())
            .and_then(|bytes| start.checked_add(bytes));
        if !start.is_multiple_of(std::mem::align_of::<BlockQ8_0>())
            || !size.is_some_and(|end| end <= mapping.len())
        {
            candle_core::bail!("invalid mapped tensor range");
        }
        Ok(Self {
            mapping: Arc::clone(mapping),
            start,
            count,
        })
    }

    fn blocks(&self) -> &[BlockQ8_0] {
        // SAFETY: construction checks alignment and bounds, and the Q8_0 block
        // fields accept all bit patterns. The mapping outlives the returned slice.
        unsafe {
            std::slice::from_raw_parts(self.mapping[self.start..].as_ptr().cast(), self.count)
        }
    }
}

impl QuantizedType for MappedBlocks {
    fn dtype(&self) -> GgmlDType {
        BlockQ8_0::DTYPE
    }
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.blocks(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.blocks(), dst)
    }
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        let stride = hidden / BlockQ8_0::BLCK_SIZE;
        if !hidden.is_multiple_of(BlockQ8_0::BLCK_SIZE) || rows * stride != self.count {
            candle_core::bail!("invalid mapped embedding shape");
        }
        let mut output = vec![0f32; ids.len() * hidden];
        for (&id, dest) in ids.iter().zip(output.chunks_exact_mut(hidden)) {
            let row = id as usize;
            if row >= rows {
                candle_core::bail!("mapped embedding id out of range");
            }
            BlockQ8_0::to_float(&self.blocks()[row * stride..(row + 1) * stride], dest);
        }
        Ok(CpuStorage::F32(output))
    }
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut out = vec![0f32; elem_count];
        BlockQ8_0::to_float(self.blocks(), &mut out);
        Ok(CpuStorage::F32(out))
    }
    fn storage_size_in_bytes(&self) -> usize {
        std::mem::size_of_val(self.blocks())
    }
    fn as_ptr(&self) -> *const u8 {
        self.blocks().as_ptr().cast()
    }
    fn block_size(&self) -> usize {
        BlockQ8_0::BLCK_SIZE
    }
    fn from_float(&mut self, _: &[f32]) {
        panic!("mapped weights are read-only")
    }
    fn from_float_imatrix(&mut self, _: &[f32], _: &[f32], _: usize) {
        panic!("mapped weights are read-only")
    }
    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }
}
