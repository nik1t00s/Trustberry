const {test,expect}=require('@playwright/test');
const fs=require('node:fs');
const path=require('node:path');
const os=require('node:os');
const {spawn}=require('node:child_process');

let home,proc,url,command,args;
const errors=[];
const root=path.resolve(__dirname,'../..');
const wait=ms=>new Promise(r=>setTimeout(r,ms));

test.describe.configure({mode:'serial'});
test.beforeAll(async()=>{
  home=fs.mkdtempSync(path.join(os.tmpdir(),'trustberry-ui-'));
  const records=Array.from({length:120},(_,i)=>({text:i%2?`СУПЕР лучший товар номер ${i}!!! Всем советую за бонус`:`Использую товар номер ${i} неделю. Упаковка и материал хорошие, сравнил с другим`,rating:i%2?5:4,label:i%2}));
  fs.writeFileSync(path.join(home,'train.json'),JSON.stringify(records));
  fs.writeFileSync(path.join(home,'batch.json'),JSON.stringify(records.slice(0,62).map(r=>({text:r.text,rating:r.rating}))));
  fs.writeFileSync(path.join(home,'label.csv'),'text;rating\n"Первый синтетический отзыв";4\n"Второй тестовый текст";5\n"Контекста недостаточно";3');
  command=process.env.TRUSTBERRY_EXE || path.join(root,'.build-env/Scripts/python.exe');
  args=process.env.TRUSTBERRY_EXE?[]:['desktop_launcher.py'];
  proc=spawn(command,args,{cwd:root,env:{...process.env,TRUSTBERRY_HOME:home,TRUSTBERRY_NO_BROWSER:'1'},windowsHide:true,stdio:'pipe'});
  let output='';proc.stderr.on('data',d=>output+=d);
  for(let i=0;i<300;i++){
    const runtime=path.join(home,'data/run/server.json');
    if(fs.existsSync(runtime)){
      url=`http://127.0.0.1:${JSON.parse(fs.readFileSync(runtime)).port}`;
      try{if((await fetch(url+'/health')).ok)return}catch{}
    }
    if(proc.exitCode!==null)throw new Error(`Server exited ${proc.exitCode}: ${output}\n${fs.existsSync(path.join(home,'data/run/server.log'))?fs.readFileSync(path.join(home,'data/run/server.log'),'utf8'):''}`);
    await wait(150);
  }
  const log=path.join(home,'data/run/server.log');
  throw new Error('Server startup timeout: '+(fs.existsSync(log)?fs.readFileSync(log,'utf8'):''));
});
test.beforeEach(async({page})=>{page.on('pageerror',e=>errors.push(e.message));await page.setViewportSize({width:1440,height:1000});await page.goto(url);await expect(page.getByText('Локальное подключение')).toBeVisible()});
test.afterAll(async()=>{
  if(url){try{const state=await (await fetch(url+'/api/state')).json();await fetch(url+'/api/exit',{method:'POST',headers:{'x-trustberry-token':state.token}})}catch{}}
  for(let i=0;i<100&&proc?.exitCode===null;i++)await wait(100);
  if(proc?.exitCode===null){proc.kill();throw new Error('Own test server did not exit gracefully')}
  if(home)fs.rmSync(home,{recursive:true,force:true});
});

test('empty state and single instance launcher',async({page})=>{
  await expect(page.getByText('Модель не обучена')).toBeVisible();
  await expect(page.getByRole('button',{name:'Проверить отзыв',exact:true})).toBeDisabled();
  const second=spawn(command,args,{cwd:root,env:{...process.env,TRUSTBERRY_HOME:home,TRUSTBERRY_NO_BROWSER:'1'},windowsHide:true});
  const code=await new Promise((resolve,reject)=>{second.once('error',reject);second.once('exit',resolve)});
  expect(code).toBe(0);expect(proc.exitCode).toBeNull();
});

test('manual labeling, retry safety, resume and export',async({page})=>{
  await page.getByRole('button',{name:'Ручная разметка',exact:true}).click();
  await page.locator('input[type=file]').setInputFiles(path.join(home,'label.csv'));
  await page.getByRole('button',{name:'Начать разметку'}).click();
  await expect(page.getByText('Первый синтетический отзыв')).toBeVisible();
  await page.getByRole('button',{name:'Без признаков накрутки'}).click();
  await expect(page.getByText('Второй тестовый текст')).toBeVisible();
  await page.getByRole('button',{name:'Подозрительный',exact:true}).click();
  await page.getByRole('button',{name:'Пропустить',exact:true}).click();
  await expect(page.getByText('Сессия завершена')).toBeVisible();
  const download=page.waitForEvent('download');await page.getByRole('link',{name:'JSONL',exact:true}).click();
  const file=await download;expect(file.suggestedFilename()).toBe('trustberry_labels.jsonl');
  await page.reload();await page.getByRole('button',{name:/label.csv/}).click();
  await expect(page.getByText('2 размечено · 1 пропущено · осталось 0')).toBeVisible();
});

test('real training and metrics',async({page})=>{
  await page.getByRole('button',{name:'Обучение модели',exact:true}).click();
  await page.locator('input[type=file]').setInputFiles(path.join(home,'train.json'));
  await page.getByLabel('Режим').selectOption('compare');
  await page.getByRole('button',{name:'Обучить модель',exact:true}).click();
  await expect(page.getByRole('heading',{name:'Активная модель'})).toBeVisible({timeout:60000});
  await expect(page.getByText('Модель готова',{exact:true})).toBeVisible();
  await expect(page.getByText('Macro-F1',{exact:true}).first()).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('review analysis and stale result clearing',async({page})=>{
  await page.getByLabel('Текст отзыва',{exact:true}).fill('СУПЕР!!! Всем советую за бонус');
  await page.getByRole('button',{name:'Проверить отзыв',exact:true}).click();
  await expect(page.locator('.score-ring')).toBeVisible();
  await page.getByLabel('Текст отзыва',{exact:true}).fill('Изменённый текст');
  await expect(page.locator('.score-ring')).toHaveCount(0);
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('batch analysis, pagination, search, classification filter and CSV download',async({page})=>{
  await page.getByRole('button',{name:'Пакетный анализ',exact:true}).click();
  await page.locator('input[type=file]').setInputFiles(path.join(home,'batch.json'));
  await page.getByRole('button',{name:'Анализировать набор'}).click();
  await expect(page.getByRole('heading',{name:'Результаты анализа'})).toBeVisible({timeout:60000});
  await expect(page.locator('tbody tr')).toHaveCount(50);
  await page.getByRole('button',{name:'Следующая страница'}).click();
  await expect(page.locator('tbody tr')).toHaveCount(12);
  await page.getByRole('button',{name:'Предыдущая страница'}).click();
  await page.getByLabel('Поиск в результатах').fill('номер 31');
  await expect(page.locator('tbody tr')).toHaveCount(1);
  await page.getByLabel('Поиск в результатах').fill('');
  await page.getByLabel('Фильтр результатов').selectOption('1');
  expect(await page.locator('tbody tr').count()).toBeGreaterThan(0);
  const promise=page.waitForEvent('download');await page.getByRole('link',{name:'CSV',exact:true}).click();
  expect((await promise).suggestedFilename()).toMatch(/_predictions.csv$/);
});

test('server rejects invalid data and UI shows useful error',async({page})=>{
  await page.getByRole('button',{name:'Ручная разметка',exact:true}).click();
  await page.locator('input[type=file]').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('not JSON')});
  await page.getByRole('button',{name:'Начать разметку'}).click();
  await expect(page.getByRole('alert')).toBeVisible();
});

for(const [width,height,theme] of [[1440,1000,'light'],[1100,760,'dark'],[940,680,'light'],[390,844,'dark']]){
  test(`layout ${width}x${height}, ${theme}`,async({page})=>{
    await page.setViewportSize({width,height});
    await page.evaluate(value=>localStorage.setItem('trustberry-theme',value),theme);await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme',theme);
    for(const name of ['Проверка отзыва','Пакетный анализ','Ручная разметка','Обучение модели']){
      await page.getByRole('button',{name,exact:true}).click();
      expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1)).toBe(true);
    }
    await page.getByRole('button',{name:'Проверка отзыва',exact:true}).click();
    fs.mkdirSync(path.join(root,'docs/screenshots'),{recursive:true});
    await page.screenshot({path:path.join(root,`docs/screenshots/${width}-${theme}.png`),fullPage:false});
  });
}

test('zoom 150 percent, keyboard focus and no JS errors',async({page})=>{
  await page.evaluate(()=>document.documentElement.style.zoom='1.5');
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1)).toBe(true);
  await page.keyboard.press('Tab');
  expect(await page.evaluate(()=>document.activeElement.tagName)).not.toBe('BODY');
  expect(errors).toEqual([]);
});

test('cold restart preserves model, history and labeling session',async({page})=>{
  const previous=await (await fetch(url+'/api/state')).json();
  page.once('dialog',d=>d.accept());
  await page.getByRole('button',{name:'Завершить Trustberry',exact:true}).click();
  for(let i=0;i<100&&proc.exitCode===null;i++)await wait(100);
  expect(proc.exitCode).toBe(0);
  proc=spawn(command,args,{cwd:root,env:{...process.env,TRUSTBERRY_HOME:home,TRUSTBERRY_NO_BROWSER:'1'},windowsHide:true,stdio:'pipe'});
  let ready=false;
  for(let i=0;i<300;i++){
    const runtime=path.join(home,'data/run/server.json');
    if(fs.existsSync(runtime)){
      url=`http://127.0.0.1:${JSON.parse(fs.readFileSync(runtime)).port}`;
      try{if((await fetch(url+'/health')).ok){ready=true;break}}catch{}
    }
    if(proc.exitCode!==null)throw new Error('Restart failed');
    await wait(150);
  }
  expect(ready).toBe(true);
  await page.goto(url);
  await expect(page.getByText('Модель готова',{exact:true})).toBeVisible();
  const current=await (await fetch(url+'/api/state')).json();
  expect(current.reviews_total).toBe(previous.reviews_total);
  expect(current.metrics.summary.model_version).toBe(previous.metrics.summary.model_version);
  expect(current.sessions[0].labeled_count).toBe(2);
  await page.getByLabel('Текст отзыва',{exact:true}).fill('Тест после перезапуска');
  await page.getByRole('button',{name:'Проверить отзыв',exact:true}).click();
  await expect(page.locator('.score-ring')).toBeVisible();
});

test('explicit server exit',async({page})=>{
  page.once('dialog',d=>d.accept());
  await page.getByRole('button',{name:'Завершить Trustberry',exact:true}).click();
  await expect(page.getByRole('heading',{name:'До встречи в Trustberry'})).toBeVisible();
  for(let i=0;i<100&&proc.exitCode===null;i++)await wait(100);
  expect(proc.exitCode).toBe(0);
});
