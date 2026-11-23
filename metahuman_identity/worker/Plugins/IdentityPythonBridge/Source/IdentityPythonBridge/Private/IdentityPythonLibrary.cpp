#include "IdentityPythonLibrary.h"
#include "StaticMeshAttributes.h"
#include "Engine/StaticMeshActor.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/SceneCapture2D.h"
#include "ShaderCompiler.h"
#include "AssetCompilingManager.h"
#include "Materials/MaterialInstance.h"
#include "MaterialShaderPrecompileMode.h"
#include "LandmarkConfigIdentityHelper.h"
#include "MetaHumanIdentityPose.h"
#include "MetaHumanIdentityParts.h"
#include "MetaHumanTemplateMeshComponent.h"
#include "MetaHumanIdentityPromotedFrames.h"
#include "MetaHumanFaceContourTrackerAsset.h"
#include "Serialization/JsonSerializer.h"
#include "Serialization/JsonWriter.h"
#include "Modules/ModuleManager.h"
#include "Engine/Texture2D.h"
#include "TextureResource.h"
#include "Editor.h"
#include "MetaHumanCharacter.h"
#include "MetaHumanCharacterEditorSubsystem.h"
#include "MetaHumanCharacterEditorSettings.h"
#include "MetaHumanFaceTextureSynthesizer.h"
#include "Interfaces/IPluginManager.h"
#include "Engine/SkeletalMesh.h"
#include "Rendering/SkeletalMeshRenderData.h"
#include "Rendering/SkeletalMeshLODRenderData.h"
#include "Rendering/SkeletalMeshModel.h"
#include "Rendering/SkeletalMeshLODModel.h"
#include "DNAToSkelMeshMap.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "HAL/FileManager.h"
#include "Engine/StaticMesh.h"
#include "MeshDescription.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Engine/TextureRenderTarget2D.h"
#include "RenderingThread.h"
#include "ImageUtils.h"

IMPLEMENT_MODULE(FDefaultModuleImpl, IdentityPythonBridge)

FString UIdentityPythonLibrary::GetAppearancePaletteJson()
{
    auto* Subsystem = GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
    // Palette-only export must also work without building a character/allocating a preview GPU scene.
    TUniquePtr<FMetaHumanFaceTextureSynthesizer> PaletteSynth;
    if (!Subsystem->IsTextureSynthesisEnabled())
    {
        PaletteSynth = MakeUnique<FMetaHumanFaceTextureSynthesizer>();
        FString ModelDir = GetDefault<UMetaHumanCharacterEditorSettings>()->TextureSynthesisModelDir.Path;
        if (ModelDir.IsEmpty())
        {
            const auto Plugin = IPluginManager::Get().FindPlugin(TEXT("MetaHumanCharacter"));
            if (!Plugin) return TEXT("{\"error\":\"MetaHumanCharacter plugin unavailable\"}");
            const FString Root = FPaths::Combine(Plugin->GetContentDir(), TEXT("Optional/TextureSynthesis"));
            TArray<FString> Folders, Valid;
            IFileManager::Get().FindFiles(Folders, *(Root / TEXT("*")), false, true);
            for (const auto& Folder : Folders)
                if (FPaths::FileExists(Root / Folder / TEXT("ts_params.json"))) Valid.Add(Root / Folder);
            if (Valid.Num() != 1) return TEXT("{\"error\":\"Set TextureSynthesisModelDir: native model directory is missing or ambiguous\"}");
            ModelDir = Valid[0];
        }
        if (!PaletteSynth->Init(ModelDir, 0))
            return TEXT("{\"error\":\"Cannot initialize native skin palette model\"}");
    }
    auto SkinTone = [&](FVector2f UV) { return PaletteSynth ? PaletteSynth->GetSkinTone(UV) : Subsystem->GetSkinTone(UV); };
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    auto Entry = [](const FString& Id, float U, float V, FLinearColor Color, bool bAlreadySRGB)
    {
        auto E = MakeShared<FJsonObject>();
        E->SetStringField(TEXT("id"), Id); E->SetNumberField(TEXT("u"), U); E->SetNumberField(TEXT("v"), V);
        const FColor C = bAlreadySRGB ? Color.ToFColor(false) : Color.ToFColorSRGB();
        TArray<TSharedPtr<FJsonValue>> RGB;
        for (uint8 Channel : { C.R, C.G, C.B }) RGB.Add(MakeShared<FJsonValueNumber>(Channel));
        E->SetArrayField(TEXT("rgb_srgb_uint8"), RGB);
        return MakeShared<FJsonValueObject>(E);
    };
    TArray<TSharedPtr<FJsonValue>> Skin, Eyes;
    for (int32 Y = 0; Y < 8; ++Y)
        for (int32 X = 0; X < 8; ++X)
        {
            const float U = (X + 0.5f) / 8, V = (Y + 0.5f) / 8;
            // The native face synthesizer documents GetSkinTone as sRGB, despite its FLinearColor type.
            Skin.Add(Entry(FString::Printf(TEXT("S%02d"), Y * 8 + X), U, V, SkinTone(FVector2f(U,V)), true));
        }
    auto* Texture = LoadObject<UTexture2D>(nullptr, TEXT("/MetaHumanCharacter/Lookdev_UHM/Eye/Textures/T_iris_color_picker.T_iris_color_picker"));
    FImage Image;
    if (!Texture || !Texture->Source.GetMipImage(Image, 0)) return TEXT("{\"error\":\"Iris color picker source unavailable\"}");
    for (int32 Y = 0; Y < 4; ++Y)
        for (int32 X = 0; X < 8; ++X)
        {
            const float U = (X + 0.5f) / 8, V = (Y + 0.5f) / 4;
            const auto Color = Image.GetOnePixelLinear(FMath::Clamp(int32(U * Image.SizeX),0,Image.SizeX-1),
                FMath::Clamp(int32(V * Image.SizeY),0,Image.SizeY-1));
            Eyes.Add(Entry(FString::Printf(TEXT("C%02d"), Y * 8 + X), U, V, Color, false));
        }
    Result->SetArrayField(TEXT("skin"),Skin); Result->SetArrayField(TEXT("iris_colors"),Eyes);
    // Export the native continuous picker, independent of the character presets.
    constexpr int32 Size = 256;
    TArray<TSharedPtr<FJsonValue>> Pixels;
    Pixels.Reserve(Size * Size);
    for (int32 Y = 0; Y < Size; ++Y)
        for (int32 X = 0; X < Size; ++X)
        {
            const FColor C = SkinTone(FVector2f((X + 0.5f) / Size, (Y + 0.5f) / Size)).ToFColor(false);
            TArray<TSharedPtr<FJsonValue>> RGB;
            for (uint8 Channel : {C.R, C.G, C.B}) RGB.Add(MakeShared<FJsonValueNumber>(Channel));
            Pixels.Add(MakeShared<FJsonValueArray>(RGB));
        }
    auto Map = MakeShared<FJsonObject>();
    Map->SetNumberField(TEXT("size"), Size);
    Map->SetStringField(TEXT("sampling"), TEXT("row-major; u=(x+0.5)/size; v=(y+0.5)/size"));
    Map->SetArrayField(TEXT("rgb_srgb_uint8"), Pixels);
    Result->SetObjectField(TEXT("skin_map"), Map);
    Result->SetStringField(TEXT("rgb_encoding"),TEXT("sRGB uint8; GetSkinTone is already sRGB; iris source pixels decoded linear then encoded once"));
    FString Json; FJsonSerializer::Serialize(Result,TJsonWriterFactory<>::Create(&Json)); return Json;
}

bool UIdentityPythonLibrary::ConfigureCompareCapture(USceneCaptureComponent2D* Capture, int32 Width, int32 Height,
    double Fx, double Fy, double Cx, double Cy)
{
    if (!Capture || !Capture->TextureTarget || Width <= 0 || Height <= 0 || Fx <= 0 || Fy <= 0
        || !FMath::IsFinite(Fx) || !FMath::IsFinite(Fy) || !FMath::IsFinite(Cx) || !FMath::IsFinite(Cy)) return false;
    // UE view coordinates before projection: right, up, forward. Reversed-Z,
    // infinite far plane. Independent fx/fy and off-center principal point.
    Capture->bUseCustomProjectionMatrix = true;
    Capture->CustomProjectionMatrix = FMatrix(
        FPlane(2 * Fx / Width, 0, 0, 0), FPlane(0, 2 * Fy / Height, 0, 0),
        FPlane(2 * Cx / Width - 1, 1 - 2 * Cy / Height, 0, 1), FPlane(0, 0, 0.1, 0));
    Capture->FOVAngle = FMath::RadiansToDegrees(2 * FMath::Atan(Width / (2 * Fx)));
    Capture->bOverride_CustomNearClippingPlane = true;
    Capture->CustomNearClippingPlane = 0.1f;
    Capture->TextureTarget->bForceLinearGamma = true;
    Capture->TextureTarget->RenderTargetFormat = RTF_RGBA16f;
    Capture->TextureTarget->InitAutoFormat(Width, Height);
    Capture->TextureTarget->UpdateResourceImmediate(true);
    Capture->CaptureSource = ESceneCaptureSource::SCS_BaseColor;
    Capture->bCaptureEveryFrame = false;
    Capture->bCaptureOnMovement = false;
    return true;
}

FString UIdentityPythonLibrary::ExportBaseColorPng(USceneCaptureComponent2D* Capture, const FString& Filename)
{
    if (!Capture || !Capture->TextureTarget) return TEXT("{\"error\":\"Missing compare capture target\"}");
    UTextureRenderTarget2D* Target = Capture->TextureTarget.Get();
    auto* Resource = Target->GameThread_GetRenderTargetResource();
    FReadSurfaceDataFlags Flags(RCM_MinMax);
    Flags.SetLinearToGamma(false);
    Capture->CaptureSource = ESceneCaptureSource::SCS_BaseColor;
    Capture->CaptureScene();
    FlushRenderingCommands();
    TArray<FLinearColor> Linear;
    if (!Resource->ReadLinearColorPixels(Linear, Flags)) return TEXT("{\"error\":\"BaseColor readback failed\"}");
    Capture->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;
    Capture->CaptureScene();
    FlushRenderingCommands();
    TArray<FLinearColor> Depth;
    if (!Resource->ReadLinearColorPixels(Depth, Flags) || Depth.Num() != Linear.Num())
        return TEXT("{\"error\":\"Depth readback failed\"}");
    Capture->CaptureSource = ESceneCaptureSource::SCS_BaseColor;
    TArray<FColor> Pixels;
    Pixels.SetNumUninitialized(Linear.Num());
    int32 Foreground = 0, ColoredForeground = 0;
    float MinDepth = FLT_MAX, MaxDepth = -FLT_MAX;
    for (int32 I = 0; I < Linear.Num(); ++I)
    {
        const bool Visible = FMath::IsFinite(Depth[I].R) && Depth[I].R > 0.1f && Depth[I].R < 60000.0f;
        MinDepth = FMath::Min(MinDepth, Depth[I].R); MaxDepth = FMath::Max(MaxDepth, Depth[I].R);
        Pixels[I] = Visible ? Linear[I].ToFColorSRGB() : FColor::Transparent;
        Pixels[I].A = Visible ? 255 : 0;
        Foreground += Visible;
        ColoredForeground += Visible && (FMath::Abs(int32(Pixels[I].R)-Pixels[I].G)>2 || FMath::Abs(int32(Pixels[I].G)-Pixels[I].B)>2);
    }
    if (!Foreground) return FString::Printf(TEXT("{\"error\":\"Calibrated camera rendered no character pixels; depth range %g to %g\"}"), double(MinDepth), double(MaxDepth));
    TArray64<uint8> Png;
    FImageUtils::PNGCompressImageArray(Target->SizeX, Target->SizeY, MakeArrayView(Pixels), Png);
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Filename), true);
    if (!FFileHelper::SaveArrayToFile(Png, *Filename)) return TEXT("{\"error\":\"PNG save failed\"}");
    return FString::Printf(TEXT("{\"width\":%d,\"height\":%d,\"foreground_pixels\":%d,\"colored_foreground_pixels\":%d,\"color_space\":\"sRGB encoded once from linear GBuffer BaseColor\"}"), Target->SizeX, Target->SizeY, Foreground,ColoredForeground);
}

FString UIdentityPythonLibrary::GetStaticMeshPositionsJson(UStaticMesh* Mesh)
{
    const auto* Description = Mesh ? Mesh->GetMeshDescription(0) : nullptr;
    if (!Description) return TEXT("{\"error\":\"Static mesh source LOD0 unavailable\"}");
    const auto Positions = Description->GetVertexPositions();
    TArray<TSharedPtr<FJsonValue>> Points;
    for (const auto V : Description->Vertices().GetElementIDs())
    {
        const auto P = Positions[V];
        TArray<TSharedPtr<FJsonValue>> XYZ;
        XYZ.Add(MakeShared<FJsonValueNumber>(P.X)); XYZ.Add(MakeShared<FJsonValueNumber>(P.Y)); XYZ.Add(MakeShared<FJsonValueNumber>(P.Z));
        Points.Add(MakeShared<FJsonValueArray>(XYZ));
    }
    const auto Result = MakeShared<FJsonObject>(); Result->SetArrayField(TEXT("positions"), Points);
    FString Json; FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json)); return Json;
}

FString UIdentityPythonLibrary::GetIdentityAlignmentJson(UMetaHumanIdentityFace* Face, UMetaHumanCharacter* Character)
{
    if (!Face || !Character) return TEXT("{\"error\":\"Missing Identity face or character\"}");
    auto* Pose = Face->FindPoseByType(EIdentityPoseType::Neutral);
    if (!Pose || !Face->TemplateMeshComponent) return TEXT("{\"error\":\"Missing neutral pose\"}");
    TArray<FVector> Rig, LeftEye, RightEye, Aligned;
    Face->GetConformalVerticesForAutoRigging(Rig, LeftEye, RightEye);
    // Capture space comes from the solved promoted-frame alignment. The
    // template component's world transform also contains editor preview offsets.
    Face->TemplateMeshComponent->GetPoseHeadMeshVertices(EIdentityPoseType::Neutral, Pose->GetHeadAlignment(),
        ETemplateVertexConversion::None, Aligned);
    if (Aligned.Num() != Rig.Num() || Rig.Num() < 3)
        return TEXT("{\"error\":\"Identity vertex correspondences unavailable\"}");
    auto Points = [](const TArray<FVector>& Vertices)
    {
        TArray<TSharedPtr<FJsonValue>> Array;
        for (const auto& P : Vertices)
        {
            TArray<TSharedPtr<FJsonValue>> XYZ;
            XYZ.Add(MakeShared<FJsonValueNumber>(P.X));
            XYZ.Add(MakeShared<FJsonValueNumber>(P.Y));
            XYZ.Add(MakeShared<FJsonValueNumber>(P.Z));
            Array.Add(MakeShared<FJsonValueArray>(XYZ));
        }
        return Array;
    };
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    Result->SetArrayField(TEXT("pose_aligned_ue"), Points(Aligned));
    Result->SetStringField(TEXT("head_alignment"), Pose->GetHeadAlignment().ToString());
    Result->SetNumberField(TEXT("schema"), 1);
    Result->SetArrayField(TEXT("rig_space"), Points(Rig));
    auto* Subsystem = GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
    const USkeletalMesh* Mesh = Subsystem->GetFaceEditMesh(Character);
    const auto Mapping = Subsystem->GetFaceDnaToSkelMeshMap(Character);
    const auto* Imported = Mesh->GetImportedModel();
    const auto* Render = Mesh->GetResourceForRendering();
    if (!Imported || !Render || Imported->LODModels.IsEmpty() || Render->LODRenderData.IsEmpty()
        || Mapping->ImportVtxToDNAMeshIndex.IsEmpty() || Mapping->ImportVtxToDNAVtxIndex.IsEmpty())
        return TEXT("{\"error\":\"Character DNA vertex mapping unavailable\"}");
    const auto& LOD = Render->LODRenderData[0];
    const auto& ImportMap = Imported->LODModels[0].MeshToImportVertexMap;
    const auto& MeshIndices = Mapping->ImportVtxToDNAMeshIndex[0];
    const auto& VertexIndices = Mapping->ImportVtxToDNAVtxIndex[0];
    TSet<uint32> Used;
    const auto* Indices = LOD.MultiSizeIndexContainer.GetIndexBuffer();
    for (const auto& Section : LOD.RenderSections)
        if (Section.MaterialIndex == 0 && !Section.bDisabled)
            for (uint32 I = Section.BaseIndex; I < Section.BaseIndex + Section.NumTriangles * 3; ++I)
                Used.Add(Indices->Get(I));
    TArray<uint32> Ordered = Used.Array();
    Ordered.Sort(); // Exactly the same order as ExportCharacterFaceObj.
    TArray<FVector> ScanPerTargetVertex, ActualTargetVertices;
    for (uint32 V : Ordered)
    {
        if (!ImportMap.IsValidIndex(V)) return TEXT("{\"error\":\"Invalid render-to-import vertex map\"}");
        // The subsystem map is already indexed by built LOD vertices. Applying
        // MeshToImportVertexMap a second time scrambles the DNA correspondence.
        const int32 ImportIndex = int32(V);
        if (!MeshIndices.IsValidIndex(ImportIndex) || !VertexIndices.IsValidIndex(ImportIndex)
            || MeshIndices[ImportIndex] != 0 || !Aligned.IsValidIndex(VertexIndices[ImportIndex]))
            return TEXT("{\"error\":\"Skin vertex has no solved-Identity head correspondence\"}");
        ScanPerTargetVertex.Add(Aligned[VertexIndices[ImportIndex]]);
        ActualTargetVertices.Add(FVector(LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(V)));
    }
    Result->SetArrayField(TEXT("target_vertex_scan_positions"), Points(ScanPerTargetVertex));
    Result->SetArrayField(TEXT("target_vertices"), Points(ActualTargetVertices));
    Result->SetNumberField(TEXT("schema"), 2);
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    return Json;
}

static FString ExportCharacterSkinObj(UMetaHumanCharacter* Character, const FString& Filename, int32 MaterialIndex, bool bBody)
{
    auto Fail = [](const FString& Message) { return FString(TEXT("{\"error\":\"")) + Message + TEXT("\"}"); };
    if (!Character || !GEditor) return Fail(TEXT("Missing character or editor"));
    auto* Subsystem = GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
    if (!Subsystem->IsObjectAddedForEditing(Character)) return Fail(TEXT("Character is not registered for editing"));
    const USkeletalMesh* Mesh = (bBody ? Subsystem->GetBodyEditMesh(Character) : Subsystem->GetFaceEditMesh(Character));
    const FSkeletalMeshRenderData* Data = Mesh->GetResourceForRendering();
    if (!Data || Data->LODRenderData.IsEmpty()) return Fail(TEXT("Face LOD0 is unavailable"));
    const FSkeletalMeshLODRenderData& LOD = Data->LODRenderData[0];
    const auto* Indices = LOD.MultiSizeIndexContainer.GetIndexBuffer();
    if (!Indices || LOD.StaticVertexBuffers.StaticMeshVertexBuffer.GetNumTexCoords() < 1)
        return Fail(TEXT("Face index buffer or UV0 is unavailable"));
    // Render vertices preserve UV seam splits. OBJ V is bottom-up, UE UV V top-down.
    TSet<uint32> Used;
    TArray<uint32> Triangles;
    for (const auto& Section : LOD.RenderSections)
    {
        if (Section.MaterialIndex != MaterialIndex || Section.bDisabled) continue;
        for (uint32 I = Section.BaseIndex; I < Section.BaseIndex + Section.NumTriangles * 3; ++I)
        {
            const uint32 V = Indices->Get(I);
            Used.Add(V);
            Triangles.Add(V);
        }
    }
    if (Triangles.IsEmpty()) return Fail(TEXT("Requested skin material has no triangles"));
    TArray<uint32> Ordered = Used.Array();
    Ordered.Sort();
    TMap<uint32, int32> Remap;
    FString Obj(TEXT("# Actual fitted MetaHuman face; LOD0; skin material; UE centimeters; OBJ UV0\n"));
    for (uint32 V : Ordered)
    {
        Remap.Add(V, Remap.Num() + 1);
        const auto P = LOD.StaticVertexBuffers.PositionVertexBuffer.VertexPosition(V);
        Obj += FString::Printf(TEXT("v %.9g %.9g %.9g\n"), double(P.X), double(P.Y), double(P.Z));
    }
    for (uint32 V : Ordered)
    {
        const auto UV = LOD.StaticVertexBuffers.StaticMeshVertexBuffer.GetVertexUV(V, 0);
        Obj += FString::Printf(TEXT("vt %.9g %.9g\n"), double(UV.X), 1.0 - double(UV.Y));
    }
    for (int32 I = 0; I < Triangles.Num(); I += 3)
    {
        const int32 A = Remap[Triangles[I]], B = Remap[Triangles[I+1]], C = Remap[Triangles[I+2]];
        // UE's raw render indices have the opposite front-face convention to
        // OBJ consumers computing right-handed cross-product normals. Positions
        // remain in UE centimeters; reverse complete corners, preserving UV0.
        Obj += FString::Printf(TEXT("f %d/%d %d/%d %d/%d\n"), A, A, C, C, B, B);
    }
    IFileManager::Get().MakeDirectory(*FPaths::GetPath(Filename), true);
    if (!FFileHelper::SaveStringToFile(Obj, *Filename, FFileHelper::EEncodingOptions::ForceUTF8WithoutBOM))
        return Fail(TEXT("Could not save face OBJ"));
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    Result->SetStringField(TEXT("mesh"), Mesh->GetPathName());
    Result->SetStringField(TEXT("coordinate_space"), TEXT("UE centimeters; fitted neutral face edit mesh"));
    Result->SetNumberField(TEXT("vertices"), Ordered.Num());
    Result->SetNumberField(TEXT("triangles"), Triangles.Num() / 3);
    Result->SetNumberField(TEXT("lod"), 0);
    Result->SetNumberField(TEXT("material_index"), MaterialIndex);
    Result->SetBoolField(TEXT("obj_v_flipped_from_ue"), true);
    Result->SetStringField(TEXT("obj_winding"), TEXT("outward; reversed from UE render index order"));
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    return Json;
}

FString UIdentityPythonLibrary::ExportCharacterFaceObj(UMetaHumanCharacter* C, const FString& F, int32 M) { return ExportCharacterSkinObj(C,F,M,false); }
FString UIdentityPythonLibrary::ExportCharacterBodyObj(UMetaHumanCharacter* C, const FString& F, int32 M) { return ExportCharacterSkinObj(C,F,M,true); }

FString UIdentityPythonLibrary::BakeBaseColor(UMaterialInterface* Material, const FString& Filename, UMetaHumanCharacter* Character, bool Body, int32 Size)
{
    if (!Material || !Character || Size < 16 || Size > 4096) return TEXT("{\"error\":\"Invalid UV capture inputs\"}");
    TArray<UMaterialInterface*> Chain;
    for (UMaterialInterface* Current=Material;Current;)
    {
        Chain.Add(Current);
        auto* Instance=Cast<UMaterialInstance>(Current);
        Current=Instance ? Instance->Parent.Get() : nullptr;
    }
    for (int32 I=Chain.Num()-1;I>=0;--I)
    {
        Chain[I]->SetMaterialUsage(MATUSAGE_StaticMesh);
        Chain[I]->ForceRecompileForRendering(EMaterialShaderPrecompileMode::Synchronous);
    }
    const bool UsageReady=Material->GetUsageByFlag(MATUSAGE_StaticMesh);
    if (GShaderCompilingManager) GShaderCompilingManager->FinishAllCompilation();
    UE_LOG(LogTemp,Display,TEXT("UV_CAPTURE_USAGE %s ready=%d enabled=%d compiling=%d"),*Material->GetPathName(),UsageReady,Material->GetUsageByFlag(MATUSAGE_StaticMesh),Material->IsCompiling());
    auto* Subsystem=GEditor->GetEditorSubsystem<UMetaHumanCharacterEditorSubsystem>();
    const USkeletalMesh* Source=Body ? Subsystem->GetBodyEditMesh(Character) : Subsystem->GetFaceEditMesh(Character);
    const auto& LOD=Source->GetResourceForRendering()->LODRenderData[0];
    const auto& VB=LOD.StaticVertexBuffers.StaticMeshVertexBuffer;
    const auto* Indices=LOD.MultiSizeIndexContainer.GetIndexBuffer();
    FMeshDescription Description;
    FStaticMeshAttributes Attr(Description);Attr.Register();
    Attr.GetVertexInstanceUVs().SetNumChannels(VB.GetNumTexCoords());
    auto Positions=Attr.GetVertexPositions();auto UVs=Attr.GetVertexInstanceUVs();
    const FPolygonGroupID Group=Description.CreatePolygonGroup();
    for (const auto& Section : LOD.RenderSections)
    {
        if (Section.MaterialIndex!=0 || Section.bDisabled) continue;
        for (uint32 I=Section.BaseIndex;I<Section.BaseIndex+Section.NumTriangles*3;I+=3)
        {
            uint32 IDs[3]={Indices->Get(I),Indices->Get(I+1),Indices->Get(I+2)};
            const auto A=VB.GetVertexUV(IDs[0],0),B=VB.GetVertexUV(IDs[1],0),C=VB.GetVertexUV(IDs[2],0);
            // Every UV chart faces the orthographic camera, regardless of chart winding.
            if ((B.X-A.X)*(C.Y-A.Y)-(B.Y-A.Y)*(C.X-A.X)<0) Swap(IDs[1],IDs[2]);
            TArray<FVertexInstanceID> Corners;
            for (uint32 V : IDs)
            {
                const auto UV=VB.GetVertexUV(V,0);
                const FVertexID Vertex=Description.CreateVertex();
                // MetaHuman body UV0 occupies UDIM 1002 (U in [1,2]); head occupies 1001.
                // Keep original UV attributes for native material routing, normalize only capture positions.
                Positions[Vertex]=FVector3f(0,(UV.X-(Body?1.5f:.5f))*100,(.5f-UV.Y)*100);
                const auto Instance=Description.CreateVertexInstance(Vertex);
                for (uint32 Channel=0;Channel<VB.GetNumTexCoords();++Channel) UVs.Set(Instance,Channel,VB.GetVertexUV(V,Channel));
                const auto N=VB.VertexTangentZ(V),T=VB.VertexTangentX(V);
                Attr.GetVertexInstanceNormals()[Instance]=FVector3f(N.X,N.Y,N.Z);
                Attr.GetVertexInstanceTangents()[Instance]=T;
                Attr.GetVertexInstanceBinormalSigns()[Instance]=1;
                FColor Color=LOD.StaticVertexBuffers.ColorVertexBuffer.GetNumVertices()>V ? LOD.StaticVertexBuffers.ColorVertexBuffer.VertexColor(V) : FColor::White;
                Attr.GetVertexInstanceColors()[Instance]=FVector4f(Color.R/255.f,Color.G/255.f,Color.B/255.f,Color.A/255.f);
                Corners.Add(Instance);
            }
            Description.CreatePolygon(Group,Corners);
            TArray<FVertexInstanceID> Reverse;
            for (int32 K=2;K>=0;--K)
            {
                const auto From=Corners[K];
                const auto To=Description.CreateVertexInstance(Description.GetVertexInstanceVertex(From));
                for (uint32 Channel=0;Channel<VB.GetNumTexCoords();++Channel) UVs.Set(To,Channel,UVs.Get(From,Channel));
                Attr.GetVertexInstanceNormals()[To]=Attr.GetVertexInstanceNormals()[From];
                Attr.GetVertexInstanceTangents()[To]=Attr.GetVertexInstanceTangents()[From];
                Attr.GetVertexInstanceBinormalSigns()[To]=Attr.GetVertexInstanceBinormalSigns()[From];
                Attr.GetVertexInstanceColors()[To]=Attr.GetVertexInstanceColors()[From];
                Reverse.Add(To);
            }
            Description.CreatePolygon(Group,Reverse);
        }
    }
    auto* Atlas=NewObject<UStaticMesh>(GetTransientPackage());
    Atlas->GetStaticMaterials().Add(FStaticMaterial(Material));
    UStaticMesh::FBuildMeshDescriptionsParams Params;Params.bFastBuild=true;Params.bBuildSimpleCollision=false;
    Params.bAllowCpuAccess=true;Params.bMarkPackageDirty=false;
    TArray<const FMeshDescription*> Descriptions{&Description};Atlas->BuildFromMeshDescriptions(Descriptions,Params);
    UWorld* World=GEditor->GetEditorWorldContext().World();
    auto* Actor=World->SpawnActor<AStaticMeshActor>();
    Actor->GetStaticMeshComponent()->SetStaticMesh(Atlas);
    Actor->GetStaticMeshComponent()->SetMaterial(0,Material);
    auto* Camera=World->SpawnActor<ASceneCapture2D>(FVector(-100,0,0),FRotator::ZeroRotator);
    auto* Capture=Camera->GetCaptureComponent2D();
    auto* Target=NewObject<UTextureRenderTarget2D>(Camera);
    Target->InitCustomFormat(Size,Size,PF_FloatRGBA,true);Target->UpdateResourceImmediate(true);
    Capture->TextureTarget=Target;
    ConfigureCompareCapture(Capture,Size,Size,Size,Size,Size*.5,Size*.5);
    Capture->bCaptureEveryFrame=false;Capture->bCaptureOnMovement=false;
    Capture->PrimitiveRenderMode=ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
    Capture->ShowOnlyComponent(Actor->GetStaticMeshComponent());
    Capture->ShowFlags.SetAtmosphere(false);Capture->ShowFlags.SetFog(false);Capture->ShowFlags.SetTonemapper(false);
    World->SendAllEndOfFrameUpdates();
    FAssetCompilingManager::Get().FinishAllCompilation();
    if (GShaderCompilingManager) GShaderCompilingManager->FinishAllCompilation();
    Actor->GetStaticMeshComponent()->MarkRenderStateDirty();
    World->SendAllEndOfFrameUpdates();
    FlushRenderingCommands();
    FString Result=ExportBaseColorPng(Capture,Filename);
    Camera->Destroy();Actor->Destroy();
    return Result;
}

FString UIdentityPythonLibrary::GetTextureStreamingStatus(const TArray<UTexture2D*>& Textures)
{
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    TArray<TSharedPtr<FJsonValue>> Entries;
    bool bAllReady = !Textures.IsEmpty();
    for (UTexture2D* Texture : Textures)
    {
        if (!Texture) { bAllReady = false; continue; }
        const bool bCompiling = Texture->IsCompiling();
        const int32 TotalMips = Texture->GetNumMips();
        const int32 ResidentMips = Texture->GetNumResidentMips();
        const bool bStreamable = Texture->RenderResourceSupportsStreaming();
        const FTextureResource* Resource = Texture->GetResource();
        const bool bRhiReady = Resource && Resource->TextureRHI.IsValid();
        const FIntPoint RhiSize = bRhiReady ? Resource->TextureRHI->GetDesc().Extent : FIntPoint::ZeroValue;
        // Synthesized MetaHuman delta maps use non-streaming custom resources;
        // their streamer mip count is zero even when their RHI texture is ready.
        const bool bReady = !bCompiling && bRhiReady && (bStreamable
            ? ResidentMips > 0 && Texture->IsFullyStreamedIn()
            : RhiSize.X >= Texture->GetSizeX() && RhiSize.Y >= Texture->GetSizeY());
        const int32 MipOffset = FMath::Clamp(TotalMips - ResidentMips, 0, 30);
        TSharedRef<FJsonObject> Entry = MakeShared<FJsonObject>();
        Entry->SetStringField(TEXT("path"), Texture->GetPathName());
        Entry->SetBoolField(TEXT("compiling"), bCompiling);
        Entry->SetBoolField(TEXT("ready"), bReady);
        Entry->SetBoolField(TEXT("supports_streaming"), bStreamable);
        Entry->SetBoolField(TEXT("rhi_ready"), bRhiReady);
        Entry->SetNumberField(TEXT("total_mips"), TotalMips);
        Entry->SetNumberField(TEXT("resident_mips"), ResidentMips);
        Entry->SetNumberField(TEXT("imported_width"), Texture->GetImportedSize().X);
        Entry->SetNumberField(TEXT("imported_height"), Texture->GetImportedSize().Y);
        Entry->SetNumberField(TEXT("resident_width"), bStreamable ? FMath::Max(1, Texture->GetSizeX() >> MipOffset) : RhiSize.X);
        Entry->SetNumberField(TEXT("resident_height"), bStreamable ? FMath::Max(1, Texture->GetSizeY() >> MipOffset) : RhiSize.Y);
        Entries.Add(MakeShared<FJsonValueObject>(Entry));
        bAllReady &= bReady;
    }
    Result->SetArrayField(TEXT("textures"), Entries);
    Result->SetBoolField(TEXT("ready"), bAllReady);
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    return Json;
}

FIntPoint UIdentityPythonLibrary::GetTrackerImageSize()
{
    return UMetaHumanIdentityPromotedFrame::DefaultTrackerImageSize;
}

bool UIdentityPythonLibrary::InitializeFrameMarkers(UMetaHumanIdentityPose* Pose, UMetaHumanIdentityPromotedFrame* Frame)
{
    if (!Pose || !Frame) return false;
    FLandmarkConfigIdentityHelper Config;
    const auto Preset = Config.GetCurvePresetFromIdentityPose(Pose->PoseType);
    const auto Size = GetTrackerImageSize();
    const auto Data = Config.GetDefaultContourDataFromConfig(FVector2D(Size.X, Size.Y), Preset);
    Frame->Modify();
    Frame->InitializeMarkersFromParsedConfig(Data, TEXT("0.1"));
    return Frame->FrameContoursContainActiveData();
}

bool UIdentityPythonLibrary::EnsureTrackerReady(UMetaHumanIdentityPose* Pose)
{
    if (!Pose) return false;
    Pose->LoadDefaultTracker();
    if (!Pose->DefaultTracker) return false;
    return Pose->DefaultTracker->CanProcess() || Pose->DefaultTracker->LoadTrackersSynchronous();
}

FString UIdentityPythonLibrary::GetFrameContoursJson(UMetaHumanIdentityPromotedFrame* Frame)
{
    if (!Frame) return TEXT("{}");
    const FFrameTrackingContourData* Data = Frame->GetFrameTrackingContourData();
    if (!Data) return TEXT("{}");
    TSharedRef<FJsonObject> Result = MakeShared<FJsonObject>();
    TSharedRef<FJsonObject> Curves = MakeShared<FJsonObject>();
    for (const auto& Pair : Data->TrackingContours)
    {
        TSharedRef<FJsonObject> Curve = MakeShared<FJsonObject>();
        TArray<TSharedPtr<FJsonValue>> Points;
        for (const auto& Point : Pair.Value.DensePoints)
        {
            TArray<TSharedPtr<FJsonValue>> XY;
            XY.Add(MakeShared<FJsonValueNumber>(Point.X));
            XY.Add(MakeShared<FJsonValueNumber>(Point.Y));
            Points.Add(MakeShared<FJsonValueArray>(XY));
        }
        Curve->SetArrayField(TEXT("points"), Points);
        Curve->SetBoolField(TEXT("active"), Pair.Value.State.bActive);
        Curve->SetBoolField(TEXT("visible"), Pair.Value.State.bVisible);
        Curves->SetObjectField(Pair.Key, Curve);
    }
    Result->SetObjectField(TEXT("curves"), Curves);
    FString Json;
    FJsonSerializer::Serialize(Result, TJsonWriterFactory<>::Create(&Json));
    return Json;
}

bool UIdentityPythonLibrary::SetEyeCrease(UMetaHumanIdentityPromotedFrame* Frame, bool bLeft, const TArray<FVector2D>& Points)
{
    if (!Frame || !Frame->ContourData || Points.Num() < 3) return false;
    const FIntPoint Size = GetTrackerImageSize();
    for (const auto& P : Points)
        if (P.ContainsNaN() || P.X < 0 || P.X >= Size.X || P.Y < 0 || P.Y >= Size.Y) return false;
    const FString Name = bLeft ? TEXT("crv_eyecrease_l") : TEXT("crv_eyecrease_r");
    auto& Contours = Frame->ContourData->FrameTrackingContourData.TrackingContours;
    auto* Curve = Contours.Find(Name);
    auto* Start = Contours.Find(Name + TEXT("_start"));
    auto* End = Contours.Find(Name + TEXT("_end"));
    if (!Curve || !Start || !End) return false;

    Frame->Modify();
    Frame->ContourData->Modify();
    Curve->DensePoints = Points;
    Curve->State.bActive = Curve->State.bVisible = true;
    Start->DensePoints = {Points[0]};
    End->DensePoints = {Points.Last()};
    Start->State.bActive = Start->State.bVisible = true;
    End->State.bActive = End->State.bVisible = true;
    for (auto* Entry : {Curve, Start, End}) Entry->DensePointsConfidence.Reset();
    Frame->ContourData->ManuallyModifiedCurves.Add(Name);
    return true;
}

FString UIdentityPythonLibrary::GetEyeLandmarkVertexIdsJson()
{
    FLandmarkConfigIdentityHelper Config;
    const auto Defs = Config.GetMarkerDefs();
    TSharedRef<FJsonObject> Curves = MakeShared<FJsonObject>();
    if (Defs.IsValid()) for (const FMarkerCurveDef& Def : Defs->CurveDefs)
    {
        if (!(Def.Name == TEXT("crv_eyelid_upper_l") || Def.Name == TEXT("crv_eyelid_upper_r") ||
              Def.Name == TEXT("crv_eyecrease_l") || Def.Name == TEXT("crv_eyecrease_r"))) continue;
        TArray<TSharedPtr<FJsonValue>> IDs;
        for (int32 ID : Def.VertexIDs) IDs.Add(MakeShared<FJsonValueNumber>(ID));
        Curves->SetArrayField(Def.Name, IDs);
    }
    FString Json;
    FJsonSerializer::Serialize(Curves, TJsonWriterFactory<>::Create(&Json));
    return Json;
}
