#ifndef SOFIE_RMODELPLUGIN
#define SOFIE_RMODELPLUGIN

#include "SOFIE/SOFIE_common.hxx"

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace SOFIE {

class RModel;

// Generator being run, so a plugin keys its target-specific work off the model's own terms.
enum class EGenerationTarget { CPU, ALPAKA };

// Points in the model's life where an optional library (e.g. quantization) rewrites the model or
// contributes to the generated code. Base SOFIE cannot link such a library, so the library
// installs itself here; generation runs unchanged when no plugin is installed.
//
// Several plugins can be installed at once. Every model calls each installed plugin's hooks in
// installation order, so a plugin must leave models it does not handle unchanged, and a hook
// must not install or remove plugins. A plugin keeps per-model state in an RModelExtension
// stored under its Name() (RModel::SetExtension).
class RModelPlugin {
public:
   virtual ~RModelPlugin() = default;

   // Unique key of the plugin: identifies it in the registry and keys its RModelExtension.
   virtual const char *Name() const = 0;

   // Runs at the start of Initialize, before any operator initializes. The only hook that may
   // replace the parsed operator list (RModel::UpdateOperators) or change operator attributes
   // that shape inference reads.
   virtual void OnParsed(RModel & /*model*/) {}

   // Runs at the end of the operator Initialize loop, once every tensor has a shape and type.
   virtual void OnInitialized(RModel & /*model*/) {}

   // Runs once per generation, after the generation options are applied and before any code is
   // written: rejects an unsupported target and installs lowered operators.
   virtual void PrepareGeneration(RModel & /*model*/, EGenerationTarget /*target*/) {}

   // Returns true when an initializer the generator would embed as a constant is instead kept as
   // a model weight (weight file and device buffer).
   virtual bool OwnsStorage(const RModel & /*model*/, const std::string & /*tensorName*/) const { return false; }

   // Returns code placed after the generated header's preamble and before the model code, given
   // the model code already generated: support functions that code calls, and comment lines.
   virtual std::string SupportCode(const RModel & /*model*/, std::string_view /*generatedCode*/) const { return {}; }
};

// ---- registry (process-wide) --------------------------------------------------------------

// Installs `plugin`. A plugin with the same Name() is replaced in place, keeping its position in
// the order; otherwise the plugin is appended and runs after those already installed.
void InstallModelPlugin(std::unique_ptr<RModelPlugin> plugin);
// Removes the plugin named `name`; returns false when none is installed.
bool RemoveModelPlugin(std::string_view name);
// Returns the plugin named `name`, or null.
RModelPlugin *FindModelPlugin(std::string_view name);
// Returns the installed plugins in the order their hooks run.
std::vector<RModelPlugin *> ActiveModelPlugins();

// ---- dispatch, used by RModel -------------------------------------------------------------

// Runs the hook on every installed plugin, in order.
void ModelPluginsOnParsed(RModel &model);
void ModelPluginsOnInitialized(RModel &model);
void ModelPluginsPrepareGeneration(RModel &model, EGenerationTarget target);
// True when any installed plugin owns the tensor's storage.
bool ModelPluginsOwnStorage(const RModel &model, const std::string &tensorName);
// The support code of every installed plugin, concatenated in order.
std::string ModelPluginsSupportCode(const RModel &model, std::string_view generatedCode);

} // namespace SOFIE

#endif
