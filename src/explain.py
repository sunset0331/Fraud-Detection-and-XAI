import shap
import matplotlib.pyplot as plt

def explain_and_save(model, name, data_sample):
    if "Isolation Forest" in name:
        explainer = shap.TreeExplainer(model)
    else:
        # KernelExplainer is slower but works for any model
        explainer = shap.KernelExplainer(model.predict, data_sample)
    
    shap_values = explainer.shap_values(data_sample)
    plt.figure()
    shap.summary_plot(shap_values, data_sample, show=False)
    plt.savefig(f'shap_{name.replace(" ", "_")}.png')
    print(f"Saved: shap_{name.replace(' ', '_')}.png")