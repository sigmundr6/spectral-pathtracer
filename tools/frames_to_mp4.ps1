param($Dir,$Out,[int]$Size=1080,[int]$Fps=25,[int]$Mbps=30)
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Media.Editing.MediaComposition,Windows.Media.Editing,ContentType=WindowsRuntime]
$null=[Windows.Media.Editing.MediaClip,Windows.Media.Editing,ContentType=WindowsRuntime]
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Storage.StorageFolder,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Media.MediaProperties.MediaEncodingProfile,Windows.Media.MediaProperties,ContentType=WindowsRuntime]
$null=[Windows.Media.Transcoding.TranscodeFailureReason,Windows.Media.Transcoding,ContentType=WindowsRuntime]
$m=[System.WindowsRuntimeSystemExtensions].GetMethods()|?{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1}
$op=$m|?{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'}|select -First 1
$pr=$m|?{$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2'}|select -First 1
function Wait-Op($a,$t){$k=$op.MakeGenericMethod($t).Invoke($null,@($a));$k.Wait();$k.Result}
$c=New-Object Windows.Media.Editing.MediaComposition
$clips=$c.Clips
$add=[System.Collections.Generic.ICollection[Windows.Media.Editing.MediaClip]].GetMethod('Add')
$d=[TimeSpan]::FromTicks(10000000/$Fps)
foreach($f in Get-ChildItem $Dir -Filter frame-*.png|sort Name){
  $s=Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
  [void]$add.Invoke($clips,@(,(Wait-Op ([Windows.Media.Editing.MediaClip]::CreateFromImageFileAsync($s,$d)) ([Windows.Media.Editing.MediaClip]))))
}
$p=[Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p)
$p.Audio=$null
$p.Video.Width=$Size;$p.Video.Height=$Size;$p.Video.Bitrate=$Mbps*1000000
$p.Video.FrameRate.Numerator=$Fps;$p.Video.FrameRate.Denominator=1
$folder=Wait-Op ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync((Split-Path $Out))) ([Windows.Storage.StorageFolder])
$file=Wait-Op ($folder.CreateFileAsync((Split-Path $Out -Leaf),[Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$k=$pr.MakeGenericMethod([Windows.Media.Transcoding.TranscodeFailureReason],[double]).Invoke($null,@($c.RenderToFileAsync($file,[Windows.Media.Editing.MediaTrimmingPreference]::Precise,$p)))
$k.Wait();"result $($k.Result) clips  duration $($c.Duration)"
