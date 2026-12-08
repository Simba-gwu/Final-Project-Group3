# Add this folder to the group repository

This submission matches Vaishali's **named folder inside the group repository**. Do not create a new GitHub repository just to follow that example.

1. Keep this ZIP in Downloads. Open the existing group repository in Terminal.
2. Check local changes before switching branches. Preserve any work you have edited.
3. Create a feature branch from current main, extract the ZIP into the repository, and inspect the new folder.

```bash
cd ~/NLP_Project/group-3-asr-noise-robustness
git status --short
git fetch origin
git switch -c srujitha-individual-project origin/main
unzip -o ~/Downloads/Srujitha_Devineni_Individual_Submission_Updated.zip -d .
git diff --check
git status --short
```

The ZIP adds only `srujitha-devineni-individual-project/`. Review its report and file list before committing. Do not stage unrelated files.

```bash
git add srujitha-devineni-individual-project
git commit -m "Add Srujitha individual dashboard contribution and report"
git push -u origin srujitha-individual-project
```

Create a pull request into the group's `main` branch. Suggested title: **Add Srujitha individual dashboard contribution and report**. Describe the report, code snapshots, provenance, and recorded checks. This package does not modify the active root dashboard or model results. Team review and merging still take place on GitHub.

If your local checkout has a different folder name, use its actual path. If the branch name already exists, inspect that branch before continuing rather than deleting or overwriting it.
