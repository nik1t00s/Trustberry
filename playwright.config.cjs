const {defineConfig}=require('@playwright/test');
module.exports=defineConfig({testDir:'tests/ui',workers:1,timeout:90000,retries:0,reporter:'list',use:{headless:true,launchOptions:{executablePath:'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe'}}});
