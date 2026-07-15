// Wait until the page is fully loaded
document.addEventListener("DOMContentLoaded", function () {

    // This object is provided by Flask from index.html
    if (typeof brandModelMap === "undefined") {
        console.warn("brandModelMap not found.");
        return;
    }

    const brandSelect = document.getElementById("brand");
    const modelSelect = document.getElementById("model");

    function updateModels() {

        const selectedBrand = brandSelect.value;

        // Remove all existing options
        modelSelect.innerHTML = "";

        // Default option
        const defaultOption = document.createElement("option");
        defaultOption.value = "";
        defaultOption.textContent = "Select Model";
        modelSelect.appendChild(defaultOption);

        // Add models for the selected brand
        if (brandModelMap[selectedBrand]) {

            brandModelMap[selectedBrand].forEach(function(model){

                const option = document.createElement("option");

                option.value = model;
                option.textContent = model;

                modelSelect.appendChild(option);

            });

        }

    }

    // Update models whenever brand changes
    brandSelect.addEventListener("change", updateModels);

    // Populate models on page load if a brand is already selected
    if (brandSelect.value !== "") {
        updateModels();
    }

});