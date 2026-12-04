import { app } from '/scripts/app.js';
import { api } from '/scripts/api.js';

const widget = (node, name) => node.widgets?.find((item) => item.name === name);

function addButton(node, label, callback) {
    const item = node.addWidget('button', label, null, callback, { serialize: false });
    item.serializeValue = () => undefined;
}

function toast(message, error = false) {
    app.extensionManager?.toast?.add({
        severity: error ? 'error' : 'success',
        summary: 'FlowHMR Ollama',
        detail: message,
        life: 5000,
    });
}

async function getModels(baseUrl) {
    const response = await api.fetchApi(`/flowhmr/ollama/models?base_url=${encodeURIComponent(baseUrl)}`);
    const data = await response.json();
    if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
    return data.models || [];
}

app.registerExtension({
    name: 'FlowHMR.OllamaPrompt',
    async beforeRegisterNodeDef(type, data) {
        if (data.name !== 'FlowHMRMiniMaxH3OllamaPrompt') return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            addButton(this, 'Refresh models', async () => {
                try {
                    const models = await getModels(widget(this, 'ollama_url')?.value || 'http://127.0.0.1:11434');
                    if (!models.length) throw new Error('No installed models on this Ollama server.');
                    const selector = widget(this, 'ollama_model');
                    if (!selector) throw new Error('Model selector is not available yet.');
                    selector.options.values = models;
                    if (!models.includes(selector.value)) selector.value = models[0];
                    const refresh = widget(this, 'refresh_models');
                    if (refresh) refresh.value = (Number(refresh.value) + 1) % 2147483647;
                    this.setDirtyCanvas(true, true);
                    toast(`Found ${models.length} installed models.`);
                } catch (error) {
                    toast(error.message, true);
                }
            });
            addButton(this, 'Unload selected now', async () => {
                try {
                    const response = await api.fetchApi('/flowhmr/ollama/unload', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            base_url: widget(this, 'ollama_url')?.value || 'http://127.0.0.1:11434',
                            model: widget(this, 'ollama_model')?.value || '',
                        }),
                    });
                    const data = await response.json();
                    if (!response.ok || data.error) throw new Error(data.error || `HTTP ${response.status}`);
                    toast(`Unloaded ${data.model}.`);
                } catch (error) {
                    toast(error.message, true);
                }
            });
            return result;
        };
    },
});
