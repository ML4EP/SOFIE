#include "SOFIE/RModelPlugin.hxx"

#include <algorithm>
#include <stdexcept>

namespace SOFIE {

namespace {
std::vector<std::unique_ptr<RModelPlugin>> &ModelPlugins()
{
   static std::vector<std::unique_ptr<RModelPlugin>> plugins;
   return plugins;
}

auto FindSlot(std::string_view name)
{
   auto &plugins = ModelPlugins();
   return std::find_if(plugins.begin(), plugins.end(),
                       [name](const std::unique_ptr<RModelPlugin> &p) { return name == p->Name(); });
}
} // namespace

void InstallModelPlugin(std::unique_ptr<RModelPlugin> plugin)
{
   if (!plugin)
      throw std::invalid_argument("SOFIE: InstallModelPlugin needs a plugin; use RemoveModelPlugin to remove one");
   auto slot = FindSlot(plugin->Name());
   if (slot != ModelPlugins().end())
      *slot = std::move(plugin);
   else
      ModelPlugins().push_back(std::move(plugin));
}

bool RemoveModelPlugin(std::string_view name)
{
   auto slot = FindSlot(name);
   if (slot == ModelPlugins().end())
      return false;
   ModelPlugins().erase(slot);
   return true;
}

RModelPlugin *FindModelPlugin(std::string_view name)
{
   auto slot = FindSlot(name);
   return slot == ModelPlugins().end() ? nullptr : slot->get();
}

std::vector<RModelPlugin *> ActiveModelPlugins()
{
   std::vector<RModelPlugin *> active;
   for (const auto &plugin : ModelPlugins())
      active.push_back(plugin.get());
   return active;
}

// A hook must not install or remove plugins: the dispatchers below iterate over the registry.
void ModelPluginsOnParsed(RModel &model)
{
   for (auto *plugin : ActiveModelPlugins())
      plugin->OnParsed(model);
}

void ModelPluginsOnInitialized(RModel &model)
{
   for (auto *plugin : ActiveModelPlugins())
      plugin->OnInitialized(model);
}

void ModelPluginsPrepareGeneration(RModel &model, EGenerationTarget target)
{
   for (auto *plugin : ActiveModelPlugins())
      plugin->PrepareGeneration(model, target);
}

bool ModelPluginsOwnStorage(const RModel &model, const std::string &tensorName)
{
   for (auto *plugin : ActiveModelPlugins())
      if (plugin->OwnsStorage(model, tensorName))
         return true;
   return false;
}

std::string ModelPluginsSupportCode(const RModel &model, std::string_view generatedCode)
{
   std::string out;
   for (auto *plugin : ActiveModelPlugins())
      out += plugin->SupportCode(model, generatedCode);
   return out;
}

} // namespace SOFIE
