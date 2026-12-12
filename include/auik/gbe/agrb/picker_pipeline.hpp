#pragma once

#include <agrb/pipeline.hpp>
#include "agrb.hpp"

namespace auik
{
    AUIK_GBE_AGRB_EXPORT bool construct_picker_pipeline(draw_pipeline &pipeline, agrb::device &device,
                                                        bool bind_pipeline = true);
    AUIK_GBE_AGRB_EXPORT bool configure_picker_pipeline(agrb::graphics_pipeline_batch::artifact &artifact,
                                                        draw_pipeline &pipeline);
} // namespace auik
