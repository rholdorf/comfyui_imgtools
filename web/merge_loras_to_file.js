import { app } from "../../scripts/app.js";

const NODE_NAME = "MergeLorasToFile";

app.registerExtension({
    name: "rholdorf.MergeLorasToFile",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_NAME) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = onNodeCreated?.apply(this, arguments);

            const box = document.createElement("div");
            box.style.cssText = [
                "box-sizing: border-box",
                "width: 100%",
                "padding: 4px 8px",
                "font: 12px sans-serif",
                "color: #d0d0d0",
                "background: rgba(0,0,0,0.25)",
                "border: 1px solid rgba(255,255,255,0.08)",
                "border-radius: 4px",
                "text-align: center",
                "white-space: normal",
                "word-break: break-word",
            ].join(";");
            box.textContent = "retained energy: —";

            // serialize:false so this readonly display never lands in widgets_values.
            const widget = this.addDOMWidget("result_info", "text", box, {
                serialize: false,
                getValue: () => box.textContent,
                setValue: (v) => { box.textContent = v ?? ""; },
            });
            widget.computeSize = () => [0, 40];
            this._rholdorfInfoBox = box;

            return ret;
        };

        // Populate the box from the ui payload the Python node returns on execution.
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            const box = this._rholdorfInfoBox;
            if (!box) return;
            const energy = message?.rholdorf_energy?.[0];
            const summary = message?.rholdorf_summary?.[0];
            if (energy != null) {
                box.textContent = `retained energy: ${energy}`;
                if (summary) box.title = summary; // full details on hover
            }
        };
    },
});
