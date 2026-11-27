# HomeWorth – Bengaluru house price predictor

HomeWorth is a static website for exploring Bengaluru house-price estimates, checking a quoted price, and comparing area-level prices.

## Files
- `index.html` – ready-to-deploy website (includes the trained model and chart images)
- `site_template.html` – source template for the website
- `house_pipeline.py` – data cleaning, model training, chart generation and site rebuild script
- `data/` – original and cleaned CSV datasets

## Run locally
Open `index.html` in a browser. No server is required for the ready-built website.

To rebuild the site from the original CSV:
```bash
python -m pip install pandas numpy seaborn matplotlib
python house_pipeline.py data/House_pricing_-_House_pricing.csv
```
Run the rebuild command from the project root. It regenerates `house_pricing_cleaned.csv` and `index.html` in the current folder.

## Push to GitHub
1. Create a new repository on GitHub. Do not add a README if you are uploading this existing project.
2. Extract this ZIP file.
3. Open the extracted `homeworth_updated` folder in VS Code.
4. Open Terminal > New Terminal and run:
```bash
git init
git add .
git commit -m "Add HomeWorth website"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```
Replace the URL with the HTTPS URL copied from your GitHub repository. If Git says a remote named `origin` already exists, use `git remote set-url origin YOUR-REPOSITORY-URL`.

## Deploy with GitHub Pages
1. Open the repository on GitHub.
2. Go to **Settings** → **Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Select branch **main** and folder **/(root)**, then click **Save**.
5. Wait for the Pages deployment to finish. Your site URL will be shown in the Pages section, usually `https://YOUR-USERNAME.github.io/YOUR-REPOSITORY/`.

Whenever you update the site, run `git add .`, `git commit -m "Update HomeWorth"` and `git push`. GitHub Pages will publish the new version automatically.

## Notes
- The introduction page is the landing page; use the navigation and feature cards to open the other sections.
- All house-price values are scaled by 10 for this Bengaluru demonstration. For example, a source value equivalent to ₹15 lakh is displayed as ₹1.50 crore. Prices are displayed in crore notation throughout. This is an illustrative rescaling, not a verified current-market valuation. Price-per-square-foot remains in rupees.
- The login is a browser-only demo, not secure account authentication.
- Predictions are indicative model estimates, not certified property valuations.
