//! Instance / physical-device capability query. `weft-cli probe` prints this
//! table; the decoder uses the same data to decide whether the cooperative
//! matrix path is legal.

use std::ffi::{c_char, CStr};

use ash::{vk, Entry, Instance};

use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct CoopProp {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub saturating: bool,
    pub scope: vk::ScopeKHR,
    pub stages: vk::ShaderStageFlags,
}

impl CoopProp {
    pub fn is_fp16_16x16x16_f32(&self) -> bool {
        self.m == 16
            && self.n == 16
            && self.k == 16
            && self.a == vk::ComponentTypeKHR::FLOAT16
            && self.b == vk::ComponentTypeKHR::FLOAT16
            && self.c == vk::ComponentTypeKHR::FLOAT32
            && self.result == vk::ComponentTypeKHR::FLOAT32
            && !self.saturating
            && self.scope == vk::ScopeKHR::SUBGROUP
            && self.stages.contains(vk::ShaderStageFlags::COMPUTE)
    }
}

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub device_name: String,
    pub device_type: String,
    pub api_version: String,
    pub driver_version: String,
    pub queue_family: u32,
    pub extensions: Vec<String>,
    pub has_coop_extension: bool,
    pub shader_float16: bool,
    pub storage_buffer_16_bit: bool,
    pub coop_feature: bool,
    pub coop_props: Vec<CoopProp>,
    pub selected: Option<CoopProp>,
    pub max_push_constants: u32,
    pub max_storage_buffer_range: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_shared_memory: u32,
    pub subgroup_size: u32,
    pub timestamp_period: f32,
}

impl GpuInfo {
    pub fn selected_reason(&self) -> String {
        if let Some(p) = &self.selected {
            format!(
                "VK_KHR_cooperative_matrix: fp16 A/B, f32 C/D, {}x{}x{}, subgroup scope, compute stage",
                p.m, p.n, p.k
            )
        } else if !self.has_coop_extension {
            "scalar: VK_KHR_cooperative_matrix is not advertised".to_string()
        } else if !self.coop_feature {
            "scalar: cooperativeMatrix feature is false".to_string()
        } else if self.coop_props.is_empty() {
            "scalar: no cooperative matrix configurations reported".to_string()
        } else {
            "scalar: no fp16 16x16x16 -> f32 subgroup configuration for compute".to_string()
        }
    }
}

pub fn cstr_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn create_entry() -> Result<Entry> {
    unsafe { Entry::load() }.map_err(|e| Error::Message(format!("cannot load Vulkan loader: {e}")))
}

pub(crate) fn create_instance(entry: &Entry) -> Result<Instance> {
    let app_name = c"weft";
    let engine = c"weft";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .application_version(vk::make_api_version(0, 0, 1, 0))
        .engine_name(engine)
        .engine_version(vk::make_api_version(0, 0, 1, 0))
        .api_version(vk::API_VERSION_1_3);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    unsafe { entry.create_instance(&create_info, None) }.map_err(Error::from)
}

pub(crate) fn pick_device(
    instance: &Instance,
) -> Result<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> {
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    let mut best: Option<(vk::PhysicalDevice, u32, vk::PhysicalDeviceProperties)> = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some((idx, _)) = families
            .iter()
            .enumerate()
            .find(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            continue;
        };
        let score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 2,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            _ => 0,
        };
        let better = best
            .as_ref()
            .map(|(_, _, p)| {
                let current = match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 2,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 0,
                };
                score > current
            })
            .unwrap_or(true);
        if better {
            best = Some((pd, idx as u32, props));
        }
    }
    best.ok_or_else(|| Error::Message("no Vulkan device with a compute queue".to_string()))
}

pub(crate) fn query_info(
    entry: &Entry,
    instance: &Instance,
    pd: vk::PhysicalDevice,
    queue_family: u32,
) -> Result<GpuInfo> {
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let extensions: Vec<String> = unsafe { instance.enumerate_device_extension_properties(pd) }?
        .iter()
        .map(|e| cstr_buf(&e.extension_name))
        .collect();
    let has_coop_extension = extensions
        .iter()
        .any(|e| e == ash::khr::cooperative_matrix::NAME.to_str().unwrap());

    let mut coop_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    features12.p_next = &mut coop_features as *mut _ as *mut std::ffi::c_void;
    let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
    features11.p_next = &mut features12 as *mut _ as *mut std::ffi::c_void;
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    features2.p_next = &mut features11 as *mut _ as *mut std::ffi::c_void;
    unsafe { instance.get_physical_device_features2(pd, &mut features2) };

    let mut coop_props = Vec::new();
    if has_coop_extension {
        let mut coop_device_props = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        props2.p_next = &mut coop_device_props as *mut _ as *mut std::ffi::c_void;
        unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
        let coop_stages = coop_device_props.cooperative_matrix_supported_stages;
        let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        coop_props = unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }?
            .into_iter()
            .map(|p| CoopProp {
                m: p.m_size,
                n: p.n_size,
                k: p.k_size,
                a: p.a_type,
                b: p.b_type,
                c: p.c_type,
                result: p.result_type,
                saturating: p.saturating_accumulation == vk::TRUE,
                scope: p.scope,
                stages: coop_stages,
            })
            .collect();
    }
    // The cooperative-matrix shaders declare the VulkanMemoryModel capability.
    let selected = coop_props
        .iter()
        .find(|p| features12.vulkan_memory_model == vk::TRUE && p.is_fp16_16x16x16_f32())
        .cloned();

    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    props2.p_next = &mut subgroup_props as *mut _ as *mut std::ffi::c_void;
    unsafe { instance.get_physical_device_properties2(pd, &mut props2) };
    let subgroup_size = subgroup_props.subgroup_size;

    Ok(GpuInfo {
        device_name: cstr_buf(&props.device_name),
        device_type: format!("{:?}", props.device_type),
        api_version: format!(
            "{}.{}.{}",
            vk::api_version_major(props.api_version),
            vk::api_version_minor(props.api_version),
            vk::api_version_patch(props.api_version)
        ),
        driver_version: format!(
            "{}.{}.{}",
            (props.driver_version >> 22) & 0x3ff,
            (props.driver_version >> 12) & 0x3ff,
            props.driver_version & 0xfff
        ),
        queue_family,
        extensions,
        has_coop_extension,
        shader_float16: features12.shader_float16 == vk::TRUE,
        storage_buffer_16_bit: features11.storage_buffer16_bit_access == vk::TRUE,
        coop_feature: coop_features.cooperative_matrix == vk::TRUE,
        coop_props,
        selected,
        max_push_constants: props.limits.max_push_constants_size,
        max_storage_buffer_range: props.limits.max_storage_buffer_range,
        min_storage_buffer_offset_alignment: props.limits.min_storage_buffer_offset_alignment,
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        subgroup_size,
        timestamp_period: props.limits.timestamp_period,
    })
}

/// Query without creating a logical device. `probe` uses this even when the
/// device cannot provide the features the decoder needs.
pub fn query() -> Result<GpuInfo> {
    let entry = create_entry()?;
    let instance = create_instance(&entry)?;
    let result = (|| {
        let (pd, qf, _) = pick_device(&instance)?;
        query_info(&entry, &instance, pd, qf)
    })();
    unsafe { instance.destroy_instance(None) };
    result
}
