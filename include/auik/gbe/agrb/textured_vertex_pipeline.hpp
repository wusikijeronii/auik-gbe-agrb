#pragma once

#include <agrb/pipeline.hpp>
#include "agrb.hpp"

namespace auik
{
    AUIK_GBE_AGRB_EXPORT bool construct_textured_vertex_pipeline(draw_pipeline &pipeline, agrb::device &device);
    AUIK_GBE_AGRB_EXPORT bool configure_textured_vertex_pipeline(agrb::graphics_pipeline_batch::artifact &artifact,
                                                                 vk::RenderPass render_pass, draw_pipeline &pipeline,
                                                                 agrb::device &device);
} // namespace auik
