#include <agrb/agrb.hpp>
#include <auik/detail/context.hpp>
#include "../src/picker/picker.hpp"

namespace auik::detail
{
    struct picker_cache_test
    {
        static void run(agrb::device &device)
        {
            context context{};
            context.frames_in_flight = 2;
            g_context = &context;
            gpu_picker picker(device);
            gpu_picker::picker_frame_data frames[2];
            picker._rects = frames;
            picker._descriptor_buffer_transforms_dirty.resize(2);
            picker._descriptor_buffer_styles_dirty.resize(2);
            agrb::managed_buffer buffer{};
            buffer.buffer_usage = vk::BufferUsageFlagBits::eStorageBuffer;
            buffer.vma_usage = VMA_MEMORY_USAGE_CPU_ONLY;
            buffer.required_flags =
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
            for (auto &frame : frames)
            {
                frame.transforms.init(device, buffer);
                frame.styles.init(device, buffer);
            }
            for (u32 i = 0; i < 130; ++i)
            {
                rect_data rect{};
                rect.bounds = {{static_cast<f32>(i), 0.f}, {10.f, 10.f}};
                rect.id.widget_id = i + 1;
                ACUL_ASSERT(picker.push_hit_rect(rect) == i);
            }
            picker.copy_frame_data(1, 0);

            rect_data first{};
            first.bounds = {{500.f, 0.f}, {10.f, 10.f}};
            first.id.widget_id = 500;
            picker.update_hit_rect(0, first);
            context.frame_id = 1;
            rect_data second = first;
            second.bounds.offset.x = 600.f;
            second.id.widget_id = 600;
            picker.update_hit_rect(1, second);
            // updating one element must not declare its stale neighbours current.
            ACUL_ASSERT(frames[1].transforms[0].offset.x == 500.f);
            ACUL_ASSERT(frames[1].styles[0].id.widget_id == 500);
            ACUL_ASSERT(frames[1].transforms[1].offset.x == 600.f);
            ACUL_ASSERT(frames[1].transforms[129].offset.x == 129.f);

            context.frame_id = 0;
            // equality with the CPU master is not equality with this frame slot.
            picker.update_hit_rect(1, second);
            ACUL_ASSERT(frames[0].transforms[1].offset.x == 600.f);
            ACUL_ASSERT(frames[0].styles[1].id.widget_id == 600);
            const auto transform_version = picker._master.transform_version;
            const auto style_version = picker._master.style_version;
            picker.update_hit_rect(1, second);
            ACUL_ASSERT(picker._master.transform_version == transform_version);
            ACUL_ASSERT(picker._master.style_version == style_version);

            picker.update_hit_rect(0, {}); // hiding an area is also a partial update.
            context.frame_id = 1;
            ACUL_ASSERT(picker.push_hit_rect(second) == 130);
            ACUL_ASSERT(frames[1].transforms[0].size.x == 0.f);
            ACUL_ASSERT(frames[1].transforms[130].offset.x == 600.f);
            // even a same-slot copy request must consult the backend's own master.
            context.frame_id = 0;
            picker.copy_frame_data(0, 0);
            ACUL_ASSERT(frames[0].transforms.size() == 131);
            ACUL_ASSERT(frames[0].transforms[130].offset.x == 600.f);
            picker.clear_hit_rects();
            context.frame_id = 1;
            ACUL_ASSERT(picker.push_hit_rect(first) == 0);
            ACUL_ASSERT(frames[1].transforms.size() == 1);
            ACUL_ASSERT(frames[1].transforms[0].offset.x == 500.f);
            picker._rects = nullptr;
            g_context = nullptr;
        }
    };
} // namespace auik::detail

int main()
{
    agrb::init_library();
    agrb::device device;
    agrb::device_runtime_data runtime;
    agrb::device_create_ctx options;
    options.set_runtime_data(&runtime);
    agrb::init_device("picker_cache_test", 1, device, &options);
    ACUL_ASSERT(device.vk_device);
    auik::detail::picker_cache_test::run(device);
    agrb::destroy_device(device);
    agrb::destroy_library();
}
