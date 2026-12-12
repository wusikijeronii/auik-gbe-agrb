#include <acul/exception/exception.hpp>
#include <acul/io/path.hpp>
#include <auik/detail/gpu_context.hpp>
#include <auik/gbe/agrb/agrb.hpp>

int main(int argc, char **argv)
{
    ACUL_ASSERT(argc == 4);
    agrb::init_library();
    umbf::registry::hashmap_resolver resolver;
    umbf::insert_default_segment_codecs(resolver);
    resolver.block_streams[static_cast<u32>(AGRB_SIGN_ID_SHADER)] = &agrb::streams::shader;
    auto *previous = umbf::registry::resolver;
    umbf::registry::resolver = &resolver;
    {
        agrb::device device;
        for (int i = 1; i <= 2; ++i)
        {
            const acul::path library_path(argv[i]);
            bool rejected = false;
            try
            {
                auto *backend = auik::create_agrb_backend(device, nullptr, library_path);
                backend->destroy_context(backend);
            }
            catch (const acul::std_exception &e)
            {
                rejected = true;
                ACUL_ASSERT(acul::string(e.what()).find(library_path.str()) != acul::string::npos);
            }
            ACUL_ASSERT(rejected);
        }
        // Loading and teardown need no GPU operations and work outside the build tree.
        auto *backend = auik::create_agrb_backend(device, nullptr, acul::path(argv[3]));
        ACUL_ASSERT(backend);
        backend->destroy_context(backend);
    }
    umbf::registry::resolver = previous;
    agrb::destroy_library();
}
