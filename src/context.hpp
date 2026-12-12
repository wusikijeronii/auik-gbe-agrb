#pragma once

#include <acul/io/path.hpp>
#include <acul/memory/shared_ptr.hpp>
#include <acul/memory/unique_ptr.hpp>
#include <acul/vector.hpp>
#include <agrb/descriptors.hpp>
#include <agrb/device.hpp>
#include <agrb/pipeline.hpp>
#include <agrb/vector.hpp>
#include <amal/vector.hpp>
#include <auik/detail/context.hpp>
#include <auik/detail/gpu_context.hpp>
#include "dirty_pages.hpp"
#include "picker/picker.hpp"

namespace auik::detail
{
    struct agrb_context final : gpu_context
    {
        agrb::device &device;
        agrb::descriptor_pool *descriptor_pool = nullptr;
        agrb::shader_cache shader_cache;
        acul::path shader_library_path;
        acul::shared_ptr<agrb::descriptor_set_layout> bindless_texture_layout = nullptr;
        vk::DescriptorSet bindless_texture_set = nullptr;
        acul::vector<vk::DescriptorImageInfo> bindless_textures;
        // canonical clip data used by the CPU and uploaded into each frame buffer on demand.
        acul::vector<amal::vec4> clip_rects_master;
        dirty_page_state clip_rects_master_pages;
        u32 clip_rects_master_version = 0u;
        agrb::vector<amal::vec4> *clip_rects = nullptr;
        dirty_page_state *clip_rects_pages = nullptr;
        u32 *clip_rects_versions = nullptr;
        bool *clip_rects_reallocated = nullptr;
        acul::unique_ptr<class gpu_picker> picker;

        agrb_context(agrb::device &device, agrb::descriptor_pool *descriptor_pool)
            : device(device), descriptor_pool(descriptor_pool)
        {
        }
    };

    inline agrb_context *get_agrb_context(gpu_context *gpu_ctx)
    {
        ACUL_ASSERT(gpu_ctx && "gpu_backend is null");
        return static_cast<agrb_context *>(gpu_ctx);
    }

    inline agrb::device &get_agrb_device(gpu_context *gpu_backend) { return get_agrb_context(gpu_backend)->device; }

    inline const acul::path &get_shader_library_path()
    {
        return get_agrb_context(get_context().gpu_ctx)->shader_library_path;
    }
} // namespace auik::detail
