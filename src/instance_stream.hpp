#pragma once

#include <acul/cstring.hpp>
#include <agrb/vector.hpp>
#include <auik/gbe/agrb/agrb.hpp>
#include <core/pipelines/stream_data.hpp>
#include "context.hpp"
#include "dirty_pages.hpp"

namespace auik::detail
{
    struct quads_style_data
    {
        u32 background_color = 0u;
        u32 border_color = 0u;
        f32 border_radius = 0.0f;
        f32 border_thickness = 0.0f;
        f32 z_order = 0.0f;
        u32 mask = 0u;
    };

    struct textures_style_data
    {
        amal::rect uv_rect;
        u32 tint_color = 0u;
        f32 z_order = 0.0f;
        u16 texture_id = 0u;
        u16 clip_id = 0u;
        u32 flags = 0u;
    };

    // Style updates compare the packed GPU records byte for byte.
    static_assert(sizeof(amal::vec2) == 2 * sizeof(f32));
    static_assert(sizeof(amal::rect) == 2 * sizeof(amal::vec2));
    static_assert(sizeof(quads_style_data) == 3 * sizeof(u32) + 3 * sizeof(f32));
    static_assert(sizeof(textures_style_data) == sizeof(amal::rect) + 2 * sizeof(u32) + sizeof(f32) + 2 * sizeof(u16));

    template <typename ID> struct instance_split_traits;

    template <> struct instance_split_traits<quads_instance_data>
    {
        using style_type = quads_style_data;

        static amal::rect transform(const quads_instance_data &v) { return v.rect; }
        static style_type style(const quads_instance_data &v)
        {
            return {v.background_color, v.border_color, v.border_radius, v.border_thickness, v.z_order, v.mask};
        }
    };

    template <> struct instance_split_traits<textures_instance_data>
    {
        using style_type = textures_style_data;

        static amal::rect transform(const textures_instance_data &v) { return v.rect; }
        static style_type style(const textures_instance_data &v)
        {
            return {v.uv_rect, v.tint_color, v.z_order, v.texture_id, v.clip_id, v.flags};
        }
    };

    inline bool equal_instance_transform(const amal::rect &a, const amal::rect &b)
    {
        return a.offset == b.offset && a.size == b.size;
    }

    template <typename ID> struct instance_master_data
    {
        // canonical CPU state. frame buffers are upload targets and are never read back for synchronization.
        using style_type = typename instance_split_traits<ID>::style_type;

        acul::vector<amal::rect> transforms;
        acul::vector<style_type> styles;
        u32 transform_version = 0u;
        u32 style_version = 0u;
        dirty_page_state transform_pages;
        dirty_page_state style_pages;
    };

    template <typename ID> struct instance_stream
    {
        using instance_type = ID;
        using style_type = typename instance_split_traits<ID>::style_type;

        instance_master_data<ID> *master = nullptr;
        agrb::vector<amal::rect> transforms;
        agrb::vector<style_type> styles;
        vk::DescriptorSet descriptor_set;
        vk::Buffer descriptor_buffer_transforms = nullptr;
        vk::Buffer descriptor_buffer_styles = nullptr;
        vk::Buffer descriptor_buffer_clip_rects = nullptr;
        u32 transform_version = 0u;
        u32 style_version = 0u;
        dirty_page_state transform_pages;
        dirty_page_state style_pages;
        bool descriptor_buffer_transforms_dirty = true;
        bool descriptor_buffer_styles_dirty = true;
    };

    template <typename ID>
    draw_data_id push_data_to_instance_stream(draw_stream *stream, const void *data, u32 frame_id)
    {
        using traits = instance_split_traits<ID>;

        auto &gpu = static_cast<instance_stream<ID> *>(stream->stream_instances)[frame_id];
        auto &master = *gpu.master;
        const auto &value = *static_cast<const ID *>(data);
        draw_data_id id{};
        id.render_id = static_cast<u32>(master.transforms.size());
        master.transforms.push_back(traits::transform(value));
        master.styles.push_back(traits::style(value));
        const u32 transform_version = next_cache_version(master.transform_version);
        const u32 style_version = next_cache_version(master.style_version);
        reset_dirty_pages(master.transform_pages, master.transforms.size(), transform_version);
        reset_dirty_pages(master.style_pages, master.styles.size(), style_version);
        const auto tr = gpu.transforms.push_back(master.transforms.back());
        const auto sr = gpu.styles.push_back(master.styles.back());
        if (tr & agrb::vector_result_flags::buffer_reallocated) gpu.descriptor_buffer_transforms_dirty = true;
        if (sr & agrb::vector_result_flags::buffer_reallocated) gpu.descriptor_buffer_styles_dirty = true;
        gpu.transform_version = transform_version;
        gpu.style_version = style_version;
        gpu.transform_pages = master.transform_pages;
        gpu.style_pages = master.style_pages;
        ++stream->draw_sizes[frame_id];
        return id;
    }

    template <typename instance_data>
    void push_data_batch_to_instance_stream(draw_stream *stream, const void *data, u32 count, draw_data_id *out_ids,
                                            u32 frame_id)
    {
        if (count == 0u) return;
        using traits = instance_split_traits<instance_data>;
        auto &gpu = static_cast<instance_stream<instance_data> *>(stream->stream_instances)[frame_id];
        auto &master = *gpu.master;
        const u32 base = static_cast<u32>(master.transforms.size());
        const auto *values = static_cast<const instance_data *>(data);
        for (u32 i = 0u; i < count; ++i)
        {
            master.transforms.push_back(traits::transform(values[i]));
            master.styles.push_back(traits::style(values[i]));
            const auto tr = gpu.transforms.push_back(master.transforms.back());
            const auto sr = gpu.styles.push_back(master.styles.back());
            if (tr & agrb::vector_result_flags::buffer_reallocated) gpu.descriptor_buffer_transforms_dirty = true;
            if (sr & agrb::vector_result_flags::buffer_reallocated) gpu.descriptor_buffer_styles_dirty = true;
        }
        const u32 transform_version = next_cache_version(master.transform_version);
        const u32 style_version = next_cache_version(master.style_version);
        reset_dirty_pages(master.transform_pages, master.transforms.size(), transform_version);
        reset_dirty_pages(master.style_pages, master.styles.size(), style_version);
        gpu.transform_version = transform_version;
        gpu.style_version = style_version;
        gpu.transform_pages = master.transform_pages;
        gpu.style_pages = master.style_pages;
        stream->draw_sizes[frame_id] += count;
        if (!out_ids) return;
        for (u32 i = 0u; i < count; ++i)
        {
            out_ids[i].render_id = base + i;
            out_ids[i].hit_id = AUIK_INVALID_DRAW_DATA_ID;
        }
    }

    template <typename instance_data>
    void update_split_instance(instance_stream<instance_data> &gpu, u32 id, const instance_data &value)
    {
        using traits = instance_split_traits<instance_data>;
        auto &master = *gpu.master;
        if (id >= master.transforms.size() || id >= gpu.transforms.size()) return;
        const auto transform = traits::transform(value);
        const auto style = traits::style(value);
        if (!equal_instance_transform(master.transforms[id], transform))
        {
            master.transforms[id] = transform;
            gpu.transforms[id] = transform;
            const u32 version = next_cache_version(master.transform_version);
            mark_dirty_page(master.transform_pages, master.transforms.size(), id, version);
            gpu.transform_version = version;
            mark_dirty_page(gpu.transform_pages, gpu.transforms.size(), id, version);
        }
        if (acul::memcmp(&master.styles[id], &style, sizeof(style)) != 0)
        {
            master.styles[id] = style;
            gpu.styles[id] = style;
            const u32 version = next_cache_version(master.style_version);
            mark_dirty_page(master.style_pages, master.styles.size(), id, version);
            gpu.style_version = version;
            mark_dirty_page(gpu.style_pages, gpu.styles.size(), id, version);
        }
    }

    template <typename instance_data>
    void update_instance_stream_data(draw_stream *stream, draw_data_id id, const void *data, u32 frame_id)
    {
        auto &gpu = static_cast<instance_stream<instance_data> *>(stream->stream_instances)[frame_id];
        update_split_instance(gpu, id.render_id, *static_cast<const instance_data *>(data));
    }

    template <typename instance_data>
    void invalidate_instance_stream_data(draw_stream *stream, draw_data_id id, u32 frame_id)
    {
        auto &gpu = static_cast<instance_stream<instance_data> *>(stream->stream_instances)[frame_id];
        auto &master = *gpu.master;
        if (id.render_id >= master.transforms.size() || id.render_id >= gpu.transforms.size()) return;
        const amal::rect invalid{{-65536.0f, -65536.0f}, {0.0f, 0.0f}};
        if (equal_instance_transform(master.transforms[id.render_id], invalid)) return;
        master.transforms[id.render_id] = invalid;
        gpu.transforms[id.render_id] = invalid;
        const u32 version = next_cache_version(master.transform_version);
        mark_dirty_page(master.transform_pages, master.transforms.size(), id.render_id, version);
        gpu.transform_version = version;
        mark_dirty_page(gpu.transform_pages, gpu.transforms.size(), id.render_id, version);
    }

    template <typename instance_data>
    void update_instance_stream_data_batch(draw_stream *stream, const draw_data_id *ids, const void *data, u32 count,
                                           u32 frame_id)
    {
        auto &gpu = static_cast<instance_stream<instance_data> *>(stream->stream_instances)[frame_id];
        const auto *values = static_cast<const instance_data *>(data);
        for (u32 i = 0u; i < count; ++i) update_split_instance(gpu, ids[i].render_id, values[i]);
    }

    template <typename Stream> void clear_instance_stream(draw_stream *stream, u32 frame_id)
    {
        auto &gpu = static_cast<Stream *>(stream->stream_instances)[frame_id];
        auto &master = *gpu.master;
        if (!master.transforms.empty()) next_cache_version(master.transform_version);
        if (!master.styles.empty()) next_cache_version(master.style_version);
        master.transforms.clear();
        master.styles.clear();
        reset_dirty_pages(master.transform_pages, 0u, master.transform_version);
        reset_dirty_pages(master.style_pages, 0u, master.style_version);
        gpu.transforms.clear();
        gpu.styles.clear();
        gpu.transform_version = master.transform_version;
        gpu.style_version = master.style_version;
        gpu.transform_pages = master.transform_pages;
        gpu.style_pages = master.style_pages;
    }

    template <typename T> bool resize_instance_buffer(agrb::vector<T> &buffer, size_t count, bool &descriptor_dirty)
    {
        if (buffer.size() == count) return true;
        buffer.clear();
        const auto result = buffer.resize(count);
        if (result & agrb::vector_result_flags::buffer_reallocated) descriptor_dirty = true;
        return result & agrb::vector_result_flags::success;
    }

    template <typename Stream> void copy_instance_stream_frame_data(draw_stream *stream, u32 dst_id, u32 src_id)
    {
        if (dst_id == src_id) return;
        auto *frames = static_cast<Stream *>(stream->stream_instances);
        auto &dst = frames[dst_id];
        auto &master = *dst.master;
        const bool transform_size_changed = dst.transforms.size() != master.transforms.size();
        const bool style_size_changed = dst.styles.size() != master.styles.size();
        if (!resize_instance_buffer(dst.transforms, master.transforms.size(), dst.descriptor_buffer_transforms_dirty) ||
            !resize_instance_buffer(dst.styles, master.styles.size(), dst.descriptor_buffer_styles_dirty))
        {
            stream->draw_sizes[dst_id] = 0u;
            return;
        }
        if (transform_size_changed || dst.transform_version != master.transform_version)
            upload_dirty_pages(dst.transforms, master.transforms, dst.transform_pages, master.transform_pages,
                               transform_size_changed);
        if (style_size_changed || dst.style_version != master.style_version)
            upload_dirty_pages(dst.styles, master.styles, dst.style_pages, master.style_pages, style_size_changed);
        dst.transform_version = master.transform_version;
        dst.style_version = master.style_version;
        stream->draw_sizes[dst_id] = static_cast<u32>(master.transforms.size());
    }

    template <typename Stream>
    bool sync_instance_stream_cache(draw_stream *stream, void *sync_ctx, gpu_context *gpu_context, u32 frame_id)
    {
        (void)sync_ctx;
        (void)gpu_context;
        if (!stream->runtime_data) return false;
        auto *state = static_cast<stream_sync_state *>(stream->runtime_data);
        if (state->buffer_versions[frame_id] != state->master_version)
        {
            copy_instance_stream_frame_data<Stream>(stream, frame_id, state->master_id);
            state->buffer_versions[frame_id] = state->master_version;
            if (state->invalidation_count > 0u) --state->invalidation_count;
            if (state->invalidation_count == 0u) state->stage_version = state->master_version;
        }
        return state->invalidation_count > 0u;
    }

    template <typename Stream> void destroy_instance_stream_gpu_data(draw_stream *stream)
    {
        const u32 count = get_context().frames_in_flight;
        instance_master_data<typename Stream::instance_type> *master = nullptr;
        for (u32 i = 0u; i < count; ++i)
        {
            auto &gpu = static_cast<Stream *>(stream->stream_instances)[i];
            if (!master) master = gpu.master;
            gpu.transforms.destroy();
            gpu.styles.destroy();
        }
        acul::release(master);
        acul::release(static_cast<Stream *>(stream->stream_instances), count);
    }

    template <typename Stream> void *create_instance_stream_gpu_data(u32 count, gpu_context *gpu_context)
    {
        auto *data = acul::alloc_n<Stream>(count);
        auto *master = acul::alloc<instance_master_data<typename Stream::instance_type>>();
        auto &device = get_agrb_device(gpu_context);
        agrb::managed_buffer buffer{.required_flags = vk::MemoryPropertyFlagBits::eHostVisible |
                                                      vk::MemoryPropertyFlagBits::eHostCoherent,
                                    .buffer_usage = vk::BufferUsageFlagBits::eStorageBuffer,
                                    .vma_usage = VMA_MEMORY_USAGE_CPU_TO_GPU};
        for (u32 i = 0u; i < count; ++i)
        {
            data[i].master = master;
            data[i].transforms.init(device, buffer);
            data[i].styles.init(device, buffer);
        }
        return data;
    }

    template <typename Stream>
    bool update_instance_descriptor_set(draw_stream *stream, Stream &gpu, gpu_context *gpu_context, u32 frame_id)
    {
        auto *pipeline = stream->pipeline;
        auto *ctx = get_agrb_context(gpu_context);
        const vk::Buffer transforms = gpu.transforms.data().vk_buffer;
        const vk::Buffer styles = gpu.styles.data().vk_buffer;
        const vk::Buffer clips = ctx->clip_rects[frame_id].data().vk_buffer;
        const bool clips_changed = ctx->clip_rects_reallocated && ctx->clip_rects_reallocated[frame_id];
        if (!transforms || !styles || !clips) return false;
        if (gpu.descriptor_set && gpu.descriptor_buffer_transforms == transforms &&
            gpu.descriptor_buffer_styles == styles && gpu.descriptor_buffer_clip_rects == clips &&
            !gpu.descriptor_buffer_transforms_dirty && !gpu.descriptor_buffer_styles_dirty && !clips_changed)
            return true;
        vk::DescriptorBufferInfo transform_info{transforms, 0, VK_WHOLE_SIZE};
        vk::DescriptorBufferInfo style_info{styles, 0, VK_WHOLE_SIZE};
        vk::DescriptorBufferInfo clip_info{clips, 0, VK_WHOLE_SIZE};
        agrb::descriptor_writer writer(*pipeline->descriptor_set_layout, *ctx->descriptor_pool);
        writer.write_buffer(0, &transform_info);
        writer.write_buffer(1, &style_info);
        writer.write_buffer(2, &clip_info);
        if (!gpu.descriptor_set)
        {
            if (!writer.build(gpu.descriptor_set)) return false;
        }
        else writer.overwrite(gpu.descriptor_set);
        gpu.descriptor_buffer_transforms = transforms;
        gpu.descriptor_buffer_styles = styles;
        gpu.descriptor_buffer_clip_rects = clips;
        gpu.descriptor_buffer_transforms_dirty = false;
        gpu.descriptor_buffer_styles_dirty = false;
        return true;
    }
} // namespace auik::detail
